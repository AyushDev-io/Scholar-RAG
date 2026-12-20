"""Lightweight Starlette + Uvicorn HTTP API bridge for ScholarRAG."""
import asyncio
import importlib.util
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import requests
from pydantic import ValidationError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import Timeout as RequestsTimeout
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.schemas import (
    ApiErrorResponse,
    CorpusStats,
    HealthResponse,
    OllamaStatusResponse,
    OverviewResponse,
    PaperRecord,
    PapersResponse,
    PipelineChunkItem,
    PipelineInspection,
    QdrantStatusResponse,
    QueryLatencies,
    QueryRequest,
    QueryResponse,
    RetrievalConfigMetrics,
    SettingsResponse,
    SuggestedQuestion,
)
from configs.config import get_settings
from configs.logger import setup_logger
from generation.citation_validator import CitationSummary, CitationValidator
from generation.grounded_answer_generator import GroundedAnswerGenerator
from generation.llm_interface import LLMInterface, LLMResponse
from generation.ollama_provider import OllamaProvider
from generation.openai_compatible_provider import (
    UpstreamLLMError,
    create_llm_provider,
    resolve_llm_config,
)
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.dense_retriever import RetrievedChunk
from retrieval.hybrid_retriever import (
    HybridRetriever,
    get_hybrid_retriever,
    reciprocal_rank_fusion,
)
from retrieval.vector_store import QdrantVectorStore
from scripts.query import reconcile_citations

logger = setup_logger("api_server")

STAGE_LABELS: Dict[str, str] = {
    "understanding_question": "Understanding question",
    "retrieving_research": "Retrieving relevant research",
    "preparing_evidence": "Preparing evidence",
    "generating_response": "Generating response",
    "validating_citations": "Validating citations",
}

PRESET_QUESTION_IDS = ("F001", "M004", "U001", "F002")

_cached_reranker: Optional[CrossEncoderReranker] = None
_cached_paper_chunk_counts: Optional[Dict[str, Dict[str, int]]] = None
_rate_limit_lock = threading.Lock()
_rate_limit_buckets: Dict[str, Deque[float]] = defaultdict(deque)


def _is_debug_mode() -> bool:
    return os.getenv("SCHOLARRAG_DEBUG", "").strip().lower() in {"1", "true", "yes"}


def _get_cors_origins() -> List[str]:
    raw = os.getenv("SCHOLARRAG_CORS_ORIGINS", "").strip()
    if raw:
        return [origin.strip() for origin in raw.split(",") if origin.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]


def _get_rate_limit_rpm() -> int:
    raw = os.getenv("SCHOLARRAG_RATE_LIMIT_RPM", "30").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 30


def _check_rate_limit(request: Request) -> None:
    """Enforces a sliding-window per-IP rate limit for query endpoints."""
    rpm = _get_rate_limit_rpm()
    if rpm <= 0:
        return

    forwarded_for = request.headers.get("x-forwarded-for", "")
    client_ip = (
        forwarded_for.split(",")[0].strip()
        if forwarded_for
        else (request.client.host if request.client else "unknown")
    )
    now = time.monotonic()
    cutoff = now - 60.0

    with _rate_limit_lock:
        bucket = _rate_limit_buckets[client_ip]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= rpm:
            raise BackendStageError(
                code="rate_limited",
                message=f"Rate limit exceeded ({rpm} requests per minute). Please retry shortly.",
                status_code=429,
            )
        bucket.append(now)


class _SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Adds defensive HTTP security headers for public deployment."""

    async def dispatch(self, request: Request, call_next) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(), microphone=(), geolocation=()"
        )
        return response


class BackendStageError(Exception):
    """Structured error tagged with an HTTP status and machine-readable code."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 500,
        detail: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = detail


class _ObservableHybridRetriever:
    """Non-intrusive proxy around HybridRetriever that records stage outputs and timings."""

    def __init__(
        self,
        base_retriever: HybridRetriever,
        on_stage: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._base = base_retriever
        self._on_stage = on_stage
        self.dense_results: List[RetrievedChunk] = []
        self.sparse_results: List[RetrievedChunk] = []
        self.rrf_results: List[RetrievedChunk] = []
        self.dense_ms: float = 0.0
        self.sparse_ms: float = 0.0
        self.rrf_ms: float = 0.0

    def retrieve(
        self, query: str, top_k: Optional[int] = None, mode: str = "hybrid"
    ) -> List[RetrievedChunk]:
        k = top_k or self._base.top_k
        if self._on_stage:
            self._on_stage("retrieving_research")

        try:
            t0 = time.perf_counter()
            self.dense_results = self._base.dense_retriever.retrieve(
                query, top_k=self._base.dense_candidates
            )
            self.dense_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            t1 = time.perf_counter()
            self.sparse_results = self._base.bm25_retriever.retrieve(
                query, top_k=self._base.sparse_candidates
            )
            self.sparse_ms = round((time.perf_counter() - t1) * 1000.0, 2)

            t2 = time.perf_counter()
            pool_limit = max(k, self._base.dense_candidates, self._base.sparse_candidates)
            self.rrf_results = reciprocal_rank_fusion(
                dense_results=self.dense_results,
                sparse_results=self.sparse_results,
                rrf_k=self._base.rrf_k,
                top_k=pool_limit,
            )
            self.rrf_ms = round((time.perf_counter() - t2) * 1000.0, 2)
        except Exception as exc:
            logger.error(f"Retrieval stage error: {exc}", exc_info=True)
            raise BackendStageError(
                code="retrieval_failure",
                message="Retrieval failed while searching indexed papers.",
                status_code=500,
                detail=str(exc) if _is_debug_mode() else None,
            ) from exc

        return self.rrf_results[:k]


class _ObservableReranker:
    """Proxy around CrossEncoderReranker that records reranked candidates."""

    def __init__(self, base_reranker: CrossEncoderReranker) -> None:
        self._base = base_reranker
        self.reranked_results: List[RetrievedChunk] = []

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        try:
            self.reranked_results = self._base.rerank(
                query=query, candidates=candidates, top_k=top_k
            )
            return self.reranked_results
        except Exception as exc:
            logger.error(f"Cross-encoder rerank error: {exc}", exc_info=True)
            raise BackendStageError(
                code="retrieval_failure",
                message="Cross-encoder reranking failed.",
                status_code=500,
                detail=str(exc) if _is_debug_mode() else None,
            ) from exc


class _ObservableLLMProvider:
    """Proxy around an LLMInterface emitting real preparing/generating stage events."""

    def __init__(
        self,
        base_llm: LLMInterface,
        on_stage: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._base = base_llm
        self._on_stage = on_stage

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        if self._on_stage:
            self._on_stage("preparing_evidence")
            self._on_stage("generating_response")
        timeout_s = getattr(self._base, "timeout_seconds", 60)
        try:
            return self._base.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except RequestsTimeout as exc:
            raise BackendStageError(
                code="generation_timeout",
                message=f"LLM generation timed out after {timeout_s}s.",
                status_code=504,
                detail=str(exc) if _is_debug_mode() else None,
            ) from exc
        except RequestsConnectionError as exc:
            raise BackendStageError(
                code="ollama_offline",
                message="Cannot reach the configured LLM generation service.",
                status_code=503,
                detail=str(exc) if _is_debug_mode() else None,
            ) from exc
        except UpstreamLLMError as exc:
            logger.warning(f"Upstream LLM error ({exc.code}, {exc.status_code}): {exc}")
            raise BackendStageError(
                code=exc.code,
                message=str(exc),
                status_code=exc.status_code,
                detail=str(exc) if _is_debug_mode() else None,
            ) from exc
        except Exception as exc:
            logger.error(f"LLM generation failure: {exc}", exc_info=True)
            raise BackendStageError(
                code="generation_failure",
                message="LLM generation failed.",
                status_code=500,
                detail=str(exc) if _is_debug_mode() else None,
            ) from exc


class _ObservableValidator:
    """Proxy around CitationValidator emitting the validating_citations stage event."""

    def __init__(
        self,
        base_validator: CitationValidator,
        on_stage: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._base = base_validator
        self._on_stage = on_stage

    def validate_answer_citations(
        self,
        answer_text: str,
        context_chunks: List[RetrievedChunk],
    ) -> CitationSummary:
        if self._on_stage:
            self._on_stage("validating_citations")
        return self._base.validate_answer_citations(
            answer_text=answer_text,
            context_chunks=context_chunks,
        )


def check_ollama_status(timeout: float = 2.0) -> OllamaStatusResponse:
    """Checks local Ollama reachability and target model availability."""
    settings = get_settings()
    base_url = settings.llm.base_url.rstrip("/")
    target_model = settings.llm.model

    try:
        resp = requests.get(f"{base_url}/api/tags", timeout=timeout)
        if resp.status_code != 200:
            return OllamaStatusResponse(
                available=False,
                model_available=False,
                model_name=target_model,
                models_installed=[],
                message=f"Ollama HTTP {resp.status_code}",
            )
        models = [m.get("name", "") for m in resp.json().get("models", [])]
        model_found = any(
            m == target_model or m.startswith(f"{target_model}:") or target_model in m
            for m in models
        )
        return OllamaStatusResponse(
            available=True,
            model_available=model_found,
            model_name=target_model,
            models_installed=models,
            message=f"Ollama online ({target_model} {'ready' if model_found else 'missing'})",
        )
    except Exception:
        return OllamaStatusResponse(
            available=False,
            model_available=False,
            model_name=target_model,
            models_installed=[],
            message="Ollama service offline",
        )


def check_qdrant_status() -> QdrantStatusResponse:
    """Checks local Qdrant persistent collection availability and point count."""
    settings = get_settings()
    qdrant_path = settings.storage.qdrant_path
    collection_name = settings.storage.collection_name
    full_path = PROJECT_ROOT / qdrant_path

    if not full_path.exists():
        return QdrantStatusResponse(
            available=False,
            points_count=0,
            collection_name=collection_name,
            message="Qdrant storage directory is missing.",
        )

    try:
        store = QdrantVectorStore(storage_path=full_path, collection_name=collection_name)
        info = store.get_collection_info()
        points = int(info.get("points_count") or 0)
        return QdrantStatusResponse(
            available=True,
            points_count=points,
            collection_name=collection_name,
            message=f"Qdrant online ({points:,} chunks indexed)",
        )
    except Exception as exc:
        logger.warning(f"Qdrant health check failed: {exc}")
        return QdrantStatusResponse(
            available=False,
            points_count=0,
            collection_name=collection_name,
            message="Qdrant vector store unavailable or locked.",
        )


def check_remote_llm_status(timeout: float = 3.0) -> OllamaStatusResponse:
    """Checks remote OpenAI-compatible LLM provider API key and endpoint reachability."""
    resolved = resolve_llm_config()
    if not resolved.api_key:
        return OllamaStatusResponse(
            available=False,
            model_available=False,
            model_name=resolved.model,
            models_installed=[],
            message=f"{resolved.display_name} API key missing",
        )

    try:
        resp = requests.get(
            f"{resolved.base_url}/models",
            headers={"Authorization": f"Bearer {resolved.api_key}"},
            timeout=timeout,
        )
        if resp.status_code != 200:
            return OllamaStatusResponse(
                available=False,
                model_available=False,
                model_name=resolved.model,
                models_installed=[],
                message=f"{resolved.display_name} HTTP {resp.status_code}",
            )
        models = [
            str(m.get("id", ""))
            for m in resp.json().get("data", [])
            if m.get("id")
        ]
        target = resolved.model
        model_found = (
            not models
            or any(
                m == target or m.endswith(f"/{target}") or m.startswith(f"{target}:")
                for m in models
            )
        )
        return OllamaStatusResponse(
            available=True,
            model_available=model_found,
            model_name=target,
            models_installed=models[:20],
            message=(
                f"{resolved.display_name} online ({target} ready)"
                if model_found
                else f"{resolved.display_name} online, model '{target}' not found (available: {', '.join(models[:5])})"
            ),
        )
    except Exception:
        return OllamaStatusResponse(
            available=False,
            model_available=False,
            model_name=resolved.model,
            models_installed=[],
            message=f"{resolved.display_name} service unreachable",
        )


def get_health_status() -> HealthResponse:
    """Aggregates active LLM provider and Qdrant service readiness."""
    resolved = resolve_llm_config()
    llm_status = (
        check_ollama_status()
        if resolved.provider == "ollama"
        else check_remote_llm_status()
    )
    qdrant = check_qdrant_status()
    is_ok = llm_status.available and llm_status.model_available and qdrant.available
    return HealthResponse(
        status="ok" if is_ok else "degraded",
        ollama=llm_status,
        qdrant=qdrant,
    )


def _is_reranker_supported() -> bool:
    """Returns True when sentence_transformers is installed for cross-encoder reranking."""
    return importlib.util.find_spec("sentence_transformers") is not None


def _get_reranker() -> CrossEncoderReranker:
    """Lazily initializes and caches CrossEncoderReranker."""
    global _cached_reranker
    if _cached_reranker is None:
        try:
            _cached_reranker = CrossEncoderReranker(hybrid_retriever=get_hybrid_retriever())
        except (ImportError, ModuleNotFoundError) as exc:
            raise BackendStageError(
                code="retrieval_failure",
                message="Cross-encoder reranking is unavailable in the slim cloud runtime.",
                status_code=400,
                detail=str(exc) if _is_debug_mode() else None,
            ) from exc
    return _cached_reranker


def _serialize_chunk(
    chunk: RetrievedChunk,
    rank: int,
    doc_index: Optional[int] = None,
    score_override: Optional[float] = None,
) -> PipelineChunkItem:
    """Converts a RetrievedChunk (or subclass) into a serialized PipelineChunkItem."""
    score = score_override if score_override is not None else float(chunk.similarity_score)
    return PipelineChunkItem(
        rank=rank,
        doc_index=doc_index,
        chunk_id=chunk.chunk_id,
        arxiv_id=chunk.arxiv_id,
        title=chunk.title,
        authors=list(chunk.authors),
        section=chunk.section,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        score=round(float(score), 4),
        rrf_score=getattr(chunk, "rrf_score", None),
        dense_rank=getattr(chunk, "dense_rank", None),
        sparse_rank=getattr(chunk, "sparse_rank", None),
        dense_score=getattr(chunk, "dense_score", None),
        sparse_score=getattr(chunk, "sparse_score", None),
        cross_encoder_score=getattr(chunk, "cross_encoder_score", None),
        reranked_rank=getattr(chunk, "reranked_rank", None),
    )


def _ensure_query_prerequisites() -> None:
    """Verifies active LLM provider, target model, and Qdrant are ready before running a query."""
    health = get_health_status()
    resolved = resolve_llm_config()
    if not health.ollama.available:
        msg = (
            "Ollama service is offline. Ensure Ollama is running and retry."
            if resolved.provider == "ollama"
            else f"{resolved.display_name} LLM service is unavailable ({health.ollama.message})."
        )
        raise BackendStageError(
            code="ollama_offline",
            message=msg,
            status_code=503,
            detail=health.ollama.message if _is_debug_mode() else None,
        )
    if not health.ollama.model_available:
        msg = (
            f"Required model '{health.ollama.model_name}' is not installed in Ollama."
            if resolved.provider == "ollama"
            else f"Configured model '{health.ollama.model_name}' was not found on {resolved.display_name}."
        )
        raise BackendStageError(
            code="model_missing",
            message=msg,
            status_code=503,
            detail=health.ollama.message if _is_debug_mode() else None,
        )
    if not health.qdrant.available:
        raise BackendStageError(
            code="qdrant_unavailable",
            message="Qdrant vector store is unavailable or locked by another process.",
            status_code=503,
            detail=health.qdrant.message if _is_debug_mode() else None,
        )


_CONVERSATIONAL_EXACT = {
    "hi",
    "hello",
    "hey",
    "hii",
    "yo",
    "hola",
    "namaste",
    "good morning",
    "good afternoon",
    "good evening",
    "test",
    "testing",
    "ping",
    "ok",
    "okay",
    "yes",
    "no",
    "nope",
    "nah",
    "yeah",
    "yep",
    "sure",
    "maybe",
    "cool",
    "nice",
    "great",
    "awesome",
    "good",
    "fine",
    "idk",
    "nothing",
    "nevermind",
    "never mind",
    "huh",
    "what",
    "why",
    "stop",
    "clear",
    "reset",
    "thanks",
    "thank you",
    "bye",
    "goodbye",
}

_CONVERSATIONAL_META_PREFIXES = (
    "who are you",
    "what are you",
    "what is scholarrag",
    "what can you do",
    "how do you work",
    "how does this work",
    "help",
    "what papers",
    "which papers",
)

_RESEARCH_DOMAIN_TERMS = {
    "lora",
    "qlora",
    "attention",
    "flashattention",
    "transformer",
    "transformers",
    "vqa",
    "c2routing",
    "speculative",
    "decoding",
    "diffusion",
    "rag",
    "bm25",
    "qdrant",
    "bge",
    "sram",
    "hopper",
    "gpu",
    "token",
    "tokens",
    "embedding",
    "embeddings",
    "gradient",
    "finetuning",
    "quantization",
    "benchmark",
    "rlhf",
    "dpo",
}


def _maybe_build_conversational_response(
    question: str,
    req: QueryRequest,
    on_stage: Optional[Callable[[str], None]] = None,
) -> Optional[QueryResponse]:
    """Handles casual greetings and assistant meta/help prompts without wasting LLM/retrieval quota."""
    normalized = re.sub(r"[^\w\s]", "", question.lower()).strip()
    if not normalized:
        return None

    words = normalized.split()
    has_research_term = any(w in _RESEARCH_DOMAIN_TERMS for w in words)
    is_exact_greeting = normalized in _CONVERSATIONAL_EXACT
    is_tiny_non_research = not has_research_term and len(normalized) <= 2 and normalized not in {"ai", "ml", "rl", "qa", "kv"}
    is_meta_prompt = (
        not has_research_term
        and len(words) <= 8
        and any(normalized == p or normalized.startswith(f"{p} ") for p in _CONVERSATIONAL_META_PREFIXES)
    )
    if not (is_exact_greeting or is_tiny_non_research or is_meta_prompt):
        return None

    settings = get_settings()
    resolved_llm = resolve_llm_config(settings)
    if on_stage:
        on_stage("retrieving_research")
        on_stage("preparing_evidence")
        on_stage("generating_response")
        on_stage("validating_citations")

    if normalized in {"thanks", "thank you", "bye", "goodbye"}:
        reply = (
            "You're welcome! Whenever you'd like to explore the 30-paper arXiv ML/NLP corpus, "
            "just ask a technical question (or open **Paper library** to browse available papers)."
        )
    else:
        reply = (
            "Hi! I'm **ScholarRAG**, a grounded research assistant over 30 indexed arXiv ML & NLP papers "
            "(1,924 chunks in Qdrant using Hybrid BGE + BM25 RRF retrieval).\n\n"
            "Ask any technical question about the corpus—for example:\n"
            "- *What is Low-Rank Adaptation (LoRA) and what efficiency benefits does it offer?*\n"
            "- *How does speculative decoding accelerate LLM inference during generation?*\n"
            "- *What dual approach does C2-Routing use to reduce inference FLOPs?*\n\n"
            "You can also browse all 30 papers in **Paper library** or test out-of-corpus abstention "
            "with a question on topics outside the corpus (such as FlashAttention-3 Hopper SRAM tiling)."
        )

    from generation.grounded_answer_generator import ContextBudgetInfo

    return QueryResponse(
        question=question,
        answer=reply,
        raw_response=reply,
        abstained=False,
        refusal_reason=None,
        retrieved_chunks=[],
        context_budget=ContextBudgetInfo(
            total_candidate_chunks=0,
            included_chunks_count=0,
            omitted_chunks_count=0,
            estimated_context_tokens=0,
            max_context_tokens=req.max_context_tokens,
        ),
        citation_summary=CitationSummary(),
        reconciled_citations=[],
        latencies=QueryLatencies(),
        pipeline=PipelineInspection(
            rrf_k=60,
            rerank_enabled=False,
            top_k=req.top_k,
            max_context_tokens=req.max_context_tokens,
            auto_expanded=False,
            effective_top_k=req.top_k,
            effective_max_context_tokens=req.max_context_tokens,
            dense_model=settings.embedding.model_name,
            sparse_algorithm="BM25Okapi",
            reranker_model=None,
            llm_model=resolved_llm.model,
        ),
    )


def execute_rag_query(
    req: QueryRequest,
    on_stage: Optional[Callable[[str], None]] = None,
) -> QueryResponse:
    """Executes the full ScholarRAG query pipeline and returns structured UI payload."""
    question = req.question.strip()
    if not question:
        raise BackendStageError(
            code="validation_error",
            message="Question cannot be empty.",
            status_code=400,
        )

    if on_stage:
        on_stage("understanding_question")

    conversational = _maybe_build_conversational_response(question, req, on_stage=on_stage)
    if conversational is not None:
        return conversational

    _ensure_query_prerequisites()

    effective_rerank = req.enable_rerank
    if effective_rerank and not _is_reranker_supported():
        logger.warning(
            "Cross-encoder reranking requested in slim cloud runtime; falling back to Hybrid RRF."
        )
        effective_rerank = False

    settings = get_settings()
    try:
        base_retriever = get_hybrid_retriever()
        observable_retriever = _ObservableHybridRetriever(base_retriever, on_stage=on_stage)
        observable_reranker = _ObservableReranker(_get_reranker()) if effective_rerank else None
    except BackendStageError:
        raise
    except Exception as exc:
        logger.error(f"Retriever initialization error: {exc}", exc_info=True)
        raise BackendStageError(
            code="retrieval_failure",
            message="Failed to initialize retrieval components.",
            status_code=500,
            detail=str(exc) if _is_debug_mode() else None,
        ) from exc

    try:
        resolved_llm = resolve_llm_config(settings)
        if resolved_llm.provider == "ollama":
            llm_provider: LLMInterface = OllamaProvider(
                base_url=resolved_llm.base_url,
                model=resolved_llm.model,
                temperature=resolved_llm.temperature,
                max_tokens=resolved_llm.max_tokens,
                timeout_seconds=resolved_llm.timeout_seconds,
                context_window=resolved_llm.context_window,
            )
        else:
            llm_provider = create_llm_provider(settings)
    except Exception as exc:
        logger.error(f"LLM provider initialization error: {exc}", exc_info=True)
        raise BackendStageError(
            code="ollama_offline",
            message="Failed to initialize configured LLM provider.",
            status_code=503,
            detail=str(exc) if _is_debug_mode() else None,
        ) from exc

    observable_llm = _ObservableLLMProvider(llm_provider, on_stage=on_stage)
    observable_validator = _ObservableValidator(CitationValidator(), on_stage=on_stage)

    generator = GroundedAnswerGenerator(
        retriever=observable_retriever,  # type: ignore[arg-type]
        reranker=observable_reranker,  # type: ignore[arg-type]
        llm=observable_llm,  # type: ignore[arg-type]
        validator=observable_validator,  # type: ignore[arg-type]
        top_k=req.top_k,
        max_context_tokens=req.max_context_tokens,
        enable_reranker=effective_rerank,
    )

    try:
        record = generator.answer_question(
            question=question,
            top_k=req.top_k,
            rerank=effective_rerank,
        )
    except BackendStageError:
        raise
    except Exception as exc:
        logger.error(f"Grounded generation pipeline error: {exc}", exc_info=True)
        raise BackendStageError(
            code="generation_failure",
            message="LLM generation failed to produce a valid answer.",
            status_code=500,
            detail=str(exc) if _is_debug_mode() else None,
        ) from exc

    auto_expanded = False
    effective_top_k = req.top_k
    effective_max_context_tokens = req.max_context_tokens

    # Adaptive retrieval fallback: if narrow top_k or tight token budget caused abstention
    # while more fused RRF candidates are already available in memory, retry once wider.
    needs_wider_k = req.top_k < 10 and len(observable_retriever.rrf_results) > req.top_k
    needs_more_tokens = (
        record.context_budget.omitted_chunks_count > 0 and req.max_context_tokens < 4000
    )
    if req.auto_expand and record.abstained and (needs_wider_k or needs_more_tokens):
        expanded_k = max(req.top_k, 12)
        expanded_tokens = max(req.max_context_tokens, 4000)
        logger.info(
            f"Adaptive retrieval expanding context from top_k={req.top_k}/tok={req.max_context_tokens} "
            f"to top_k={expanded_k}/tok={expanded_tokens} after abstention."
        )
        expanded_generator = GroundedAnswerGenerator(
            retriever=observable_retriever,  # type: ignore[arg-type]
            reranker=observable_reranker,  # type: ignore[arg-type]
            llm=observable_llm,  # type: ignore[arg-type]
            validator=observable_validator,  # type: ignore[arg-type]
            top_k=expanded_k,
            max_context_tokens=expanded_tokens,
            enable_reranker=effective_rerank,
        )
        try:
            expanded_record = expanded_generator.answer_question(
                question=question,
                top_k=expanded_k,
                rerank=effective_rerank,
                pre_retrieved_chunks=observable_retriever.rrf_results,
            )
            if not expanded_record.abstained:
                expanded_record.retrieval_latency = record.retrieval_latency
                expanded_record.generation_latency = round(
                    record.generation_latency + expanded_record.generation_latency, 4
                )
                expanded_record.total_latency = round(
                    record.total_latency + expanded_record.total_latency, 4
                )
                record = expanded_record
                auto_expanded = True
                effective_top_k = expanded_k
                effective_max_context_tokens = expanded_tokens
        except Exception as exc:
            logger.warning(
                f"Adaptive expansion fallback failed ({exc}); preserving initial abstention."
            )

    if record.abstained and on_stage:
        on_stage("validating_citations")

    reconciled = reconcile_citations(
        citations=record.citation_summary.citations,
        context_chunks=record.retrieved_chunks,
    )

    return QueryResponse(
        question=record.question,
        answer=record.answer,
        raw_response=record.raw_response,
        abstained=record.abstained,
        refusal_reason=record.refusal_reason,
        retrieved_chunks=[
            _serialize_chunk(c, rank=idx, doc_index=idx)
            for idx, c in enumerate(record.retrieved_chunks, 1)
        ],
        context_budget=record.context_budget,
        citation_summary=record.citation_summary,
        reconciled_citations=reconciled,
        latencies=QueryLatencies(
            retrieval_s=record.retrieval_latency,
            rerank_s=record.rerank_latency,
            generation_s=record.generation_latency,
            total_s=record.total_latency,
            dense_ms=observable_retriever.dense_ms,
            sparse_ms=observable_retriever.sparse_ms,
            rrf_ms=observable_retriever.rrf_ms,
        ),
        pipeline=PipelineInspection(
            rrf_k=base_retriever.rrf_k,
            rerank_enabled=effective_rerank,
            top_k=req.top_k,
            max_context_tokens=req.max_context_tokens,
            auto_expanded=auto_expanded,
            effective_top_k=effective_top_k,
            effective_max_context_tokens=effective_max_context_tokens,
            dense_model=settings.embedding.model_name,
            sparse_algorithm="BM25Okapi",
            reranker_model=settings.reranker.model_name if req.enable_rerank else None,
            llm_model=resolve_llm_config(settings).model,
            dense_candidates=[
                _serialize_chunk(c, rank=idx)
                for idx, c in enumerate(observable_retriever.dense_results, 1)
            ],
            sparse_candidates=[
                _serialize_chunk(
                    c,
                    rank=idx,
                    score_override=getattr(c, "bm25_score", c.similarity_score),
                )
                for idx, c in enumerate(observable_retriever.sparse_results, 1)
            ],
            rrf_candidates=[
                _serialize_chunk(c, rank=idx)
                for idx, c in enumerate(observable_retriever.rrf_results, 1)
            ],
            reranked_candidates=[
                _serialize_chunk(c, rank=idx)
                for idx, c in enumerate(
                    observable_reranker.reranked_results if observable_reranker else [], 1
                )
            ],
        ),
    )


def _scroll_qdrant_chunk_counts() -> Tuple[bool, Optional[Dict[str, Dict[str, int]]]]:
    """Scrolls Qdrant payloads once to compute per-paper total and non-reference chunk counts."""
    global _cached_paper_chunk_counts
    if _cached_paper_chunk_counts is not None:
        return True, _cached_paper_chunk_counts

    settings = get_settings()
    full_path = PROJECT_ROOT / settings.storage.qdrant_path
    if not full_path.exists():
        return False, None

    try:
        store = QdrantVectorStore(
            storage_path=full_path,
            collection_name=settings.storage.collection_name,
        )
        counts: Dict[str, Dict[str, int]] = {}
        offset = None
        while True:
            points, next_offset = store.client.scroll(
                collection_name=store.collection_name,
                limit=500,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                payload = point.payload or {}
                arxiv_id = str(payload.get("arxiv_id", ""))
                if not arxiv_id:
                    continue
                entry = counts.setdefault(arxiv_id, {"total": 0, "non_ref": 0})
                entry["total"] += 1
                if payload.get("section") != "References":
                    entry["non_ref"] += 1
            if next_offset is None or not points:
                break
            offset = next_offset
        _cached_paper_chunk_counts = counts
        return True, counts
    except Exception as exc:
        logger.warning(f"Could not compute per-paper chunk counts from Qdrant: {exc}")
        return False, None


def load_papers_corpus() -> PapersResponse:
    """Loads the 30-paper metadata corpus and attaches indexed chunk counts when available."""
    settings = get_settings()
    metadata_path = settings.arxiv.get_metadata_path()
    qdrant_available, counts_map = _scroll_qdrant_chunk_counts()

    papers: List[PaperRecord] = []
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                data = json.loads(raw)
                arxiv_id = data["arxiv_id"]
                chunk_info = counts_map.get(arxiv_id) if counts_map else None
                papers.append(
                    PaperRecord(
                        arxiv_id=arxiv_id,
                        version=data.get("version", "v1"),
                        title=data.get("title", ""),
                        authors=data.get("authors", []),
                        abstract=data.get("abstract", ""),
                        categories=data.get("categories", []),
                        primary_category=data.get("primary_category", ""),
                        published_date=data.get("published_date", ""),
                        pdf_url=data.get("pdf_url", ""),
                        doi=data.get("doi"),
                        ingestion_status=data.get("ingestion_status", "unknown"),
                        indexed_chunks=chunk_info["total"] if chunk_info else None,
                        non_reference_chunks=chunk_info["non_ref"] if chunk_info else None,
                    )
                )

    total_chunks = sum(v["total"] for v in counts_map.values()) if counts_map else None
    non_ref_chunks = sum(v["non_ref"] for v in counts_map.values()) if counts_map else None

    return PapersResponse(
        corpus_stats=CorpusStats(
            total_papers=len(papers),
            total_chunks=total_chunks,
            non_reference_chunks=non_ref_chunks,
            qdrant_available=qdrant_available,
        ),
        papers=papers,
    )


def load_system_overview() -> OverviewResponse:
    """Loads verified offline benchmark metrics directly from evaluation artifacts."""
    eval_dataset_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    ablation_path = PROJECT_ROOT / "evaluation" / "results" / "retrieval_ablation_results.json"
    generation_path = PROJECT_ROOT / "evaluation" / "results" / "grounded_generation_summary.json"

    with open(eval_dataset_path, "r", encoding="utf-8") as f:
        dataset_json = json.load(f)
    with open(ablation_path, "r", encoding="utf-8") as f:
        ablation_json = json.load(f)
    with open(generation_path, "r", encoding="utf-8") as f:
        generation_json = json.load(f)

    stats = dataset_json.get("statistics", {})
    questions = dataset_json.get("questions", [])
    question_by_id = {q["question_id"]: q for q in questions}
    suggested = [
        SuggestedQuestion(
            question_id=q["question_id"],
            question_type=q["question_type"],
            difficulty=q["difficulty"],
            topic=q["topic"],
            question=q["question"],
        )
        for qid in PRESET_QUESTION_IDS
        if (q := question_by_id.get(qid)) is not None
    ]

    configs_raw = ablation_json.get("configurations", {})
    retrieval_configs: List[RetrievalConfigMetrics] = []
    for cfg in configs_raw.values():
        overall = cfg.get("answerable_overall", {})
        total_lat = cfg.get("latencies", {}).get("total_pipeline", {})
        retrieval_configs.append(
            RetrievalConfigMetrics(
                config_name=cfg["config_name"],
                strategy=cfg["strategy"],
                query_instruction_enabled=bool(cfg.get("query_instruction_enabled")),
                ce_candidate_pool=cfg.get("ce_candidate_pool"),
                output_top_k=int(cfg["output_top_k"]),
                recall_at_5=float(overall.get("mean_recall@5", 0.0)),
                recall_at_10=float(overall.get("mean_recall@10", 0.0)),
                complete_at_5=float(overall.get("complete_evidence_set@5", 0.0)),
                complete_at_10=float(overall.get("complete_evidence_set@10", 0.0)),
                mrr=float(overall.get("mean_mrr", 0.0)),
                ndcg_at_10=float(overall.get("mean_ndcg@10", 0.0)),
                latency_p50_ms=float(total_lat.get("p50_ms", 0.0)),
                latency_mean_ms=float(total_lat.get("mean_ms", 0.0)),
            )
        )

    default_hybrid = configs_raw.get("hybrid_no_instr_k10", {})
    default_overall = default_hybrid.get("answerable_overall", {})
    default_lat = default_hybrid.get("latencies", {}).get("total_pipeline", {})

    gen_all = generation_json.get("aggregate_all_75", {})
    gen_citations = gen_all.get("citations", {})
    gen_behavior = gen_all.get("generation_behavior", {})
    gen_latency = gen_all.get("latency_seconds", {})
    gen_unans = generation_json.get("aggregate_unanswerable_25", {}).get(
        "generation_behavior", {}
    )

    papers_resp = load_papers_corpus()

    return OverviewResponse(
        benchmark_name=ablation_json.get("environment", {}).get(
            "benchmark", "scholarrag_eval_v1_frozen"
        ),
        corpus_papers=papers_resp.corpus_stats.total_papers or 30,
        corpus_chunks=papers_resp.corpus_stats.total_chunks or 1924,
        total_questions=int(stats.get("total_questions", 75)),
        composition={
            "single_hop": int(stats.get("single_hop_count", 30)),
            "multi_chunk": int(stats.get("multi_chunk_count", 20)),
            "unanswerable": int(stats.get("unanswerable_count", 25)),
        },
        retrieval_highlight={
            "config_name": "hybrid_no_instr_k10",
            "evaluated_questions": 50,
            "recall_at_10": float(default_overall.get("mean_recall@10", 0.0)),
            "mrr": float(default_overall.get("mean_mrr", 0.0)),
            "complete_evidence_set_at_10": float(
                default_overall.get("complete_evidence_set@10", 0.0)
            ),
            "ndcg_at_10": float(default_overall.get("mean_ndcg@10", 0.0)),
            "p50_latency_ms": float(default_lat.get("p50_ms", 0.0)),
        },
        generation_highlight={
            "model": generation_json.get("configuration", {}).get("model", "qwen2.5:3b"),
            "evaluated_questions": int(gen_all.get("total_questions", 75)),
            "substantive_answers": int(gen_behavior.get("substantive_answers_count", 39)),
            "abstentions": int(gen_behavior.get("abstained_count", 36)),
            "unanswerable_abstention_rate": float(gen_unans.get("abstention_rate", 0.96)),
            "level1_citation_validity_rate": float(
                gen_citations.get("citation_validity_rate", 0.0)
            ),
            "valid_citations_count": int(gen_citations.get("valid_citations_count", 0)),
            "total_citations_emitted": int(gen_citations.get("total_citations_emitted", 0)),
            "mean_generation_s": float(gen_latency.get("mean_generation", 0.0)),
            "p50_generation_s": float(gen_latency.get("p50_generation", 0.0)),
            "level3_status": "not_evaluated",
        },
        retrieval_configs_count=len(retrieval_configs),
        retrieval_configs=retrieval_configs,
        suggested_questions=suggested,
    )


def load_settings_summary() -> SettingsResponse:
    """Returns sanitized backend model and retrieval defaults from configs/settings.yaml."""
    settings = get_settings()
    resolved_llm = resolve_llm_config(settings)
    return SettingsResponse(
        llm={
            "provider": resolved_llm.provider,
            "model": resolved_llm.model,
            "temperature": resolved_llm.temperature,
            "max_tokens": resolved_llm.max_tokens,
            "context_window": resolved_llm.context_window,
            "timeout_seconds": resolved_llm.timeout_seconds,
        },
        embedding={
            "provider": settings.embedding.provider,
            "model_name": (
                settings.embedding.cf_model
                if settings.embedding.provider.strip().lower() == "cloudflare"
                else settings.embedding.model_name
            ),
            "dimension": settings.embedding.dimension,
            "device": (
                "cloudflare_api"
                if settings.embedding.provider.strip().lower() == "cloudflare"
                else settings.embedding.device
            ),
        },
        reranker={
            "available": _is_reranker_supported(),
            "model_name": settings.reranker.model_name,
            "candidate_pool_size": settings.reranker.candidate_pool_size,
            "top_k": settings.reranker.top_k,
            "device": settings.reranker.device,
        },
        storage={
            "qdrant_path": settings.storage.qdrant_path,
            "collection_name": settings.storage.collection_name,
            "exclude_sections": settings.retrieval.exclude_sections,
        },
        defaults={
            "top_k": 10,
            "enable_rerank": False,
            "max_context_tokens": 3200,
        },
    )


def _error_json(
    code: str, message: str, status_code: int, detail: Optional[str] = None
) -> JSONResponse:
    payload = ApiErrorResponse(code=code, message=message, detail=detail)
    return JSONResponse(payload.model_dump(), status_code=status_code)


async def _parse_query_request(request: Request) -> QueryRequest:
    try:
        body = await request.json()
    except Exception as exc:
        raise BackendStageError(
            "validation_error",
            "Invalid JSON payload.",
            400,
            str(exc) if _is_debug_mode() else None,
        ) from exc
    try:
        return QueryRequest(**body)
    except ValidationError as exc:
        raise BackendStageError(
            "validation_error",
            "Invalid query parameters.",
            422,
            str(exc) if _is_debug_mode() else None,
        ) from exc


async def health_endpoint(_request: Request) -> JSONResponse:
    return JSONResponse(get_health_status().model_dump())


async def settings_endpoint(_request: Request) -> JSONResponse:
    return JSONResponse(load_settings_summary().model_dump())


async def papers_endpoint(_request: Request) -> JSONResponse:
    return JSONResponse(load_papers_corpus().model_dump())


async def overview_endpoint(_request: Request) -> JSONResponse:
    return JSONResponse(load_system_overview().model_dump())


async def query_endpoint(request: Request) -> JSONResponse:
    try:
        _check_rate_limit(request)
        req = await _parse_query_request(request)
        result = await asyncio.to_thread(execute_rag_query, req)
        return JSONResponse(result.model_dump())
    except BackendStageError as exc:
        return _error_json(exc.code, exc.message, exc.status_code, exc.detail)


def _format_sse(event_name: str, data: Dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"


async def query_stream_endpoint(request: Request) -> StreamingResponse:
    try:
        _check_rate_limit(request)
        req = await _parse_query_request(request)
    except BackendStageError as exc:
        async def _err_stream():
            yield _format_sse(
                "error",
                ApiErrorResponse(
                    code=exc.code, message=exc.message, detail=exc.detail
                ).model_dump(),
            )

        return StreamingResponse(
            _err_stream(), media_type="text/event-stream", status_code=exc.status_code
        )

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Tuple[str, Dict[str, Any]]] = asyncio.Queue()

    def _emit_stage(stage: str) -> None:
        loop.call_soon_threadsafe(
            queue.put_nowait,
            ("stage", {"stage": stage, "label": STAGE_LABELS.get(stage, stage)}),
        )

    def _worker() -> None:
        try:
            result = execute_rag_query(req, on_stage=_emit_stage)
            loop.call_soon_threadsafe(queue.put_nowait, ("result", result.model_dump()))
        except BackendStageError as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                (
                    "error",
                    ApiErrorResponse(
                        code=exc.code, message=exc.message, detail=exc.detail
                    ).model_dump(),
                ),
            )
        except Exception as exc:
            logger.error(f"Unexpected stream worker error: {exc}", exc_info=True)
            loop.call_soon_threadsafe(
                queue.put_nowait,
                (
                    "error",
                    ApiErrorResponse(
                        code="generation_failure",
                        message="Unexpected backend error.",
                        detail=str(exc) if _is_debug_mode() else None,
                    ).model_dump(),
                ),
            )
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("__done__", {}))

    async def event_generator():
        worker_task = asyncio.create_task(asyncio.to_thread(_worker))
        try:
            while True:
                event_name, payload = await queue.get()
                if event_name == "__done__":
                    break
                yield _format_sse(event_name, payload)
        finally:
            if not worker_task.done():
                await worker_task

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend" / "dist"


async def spa_fallback_endpoint(request: Request) -> Response:
    """Serves built static frontend files or index.html when frontend/dist is present."""
    if not FRONTEND_DIST_DIR.exists():
        return _error_json(
            "frontend_not_built",
            "Production frontend build not found. Run `npm run build` in frontend/ or use Vite dev server.",
            404,
        )

    rel_path = request.path_params.get("path", "").lstrip("/")
    dist_root = FRONTEND_DIST_DIR.resolve()
    if rel_path:
        candidate = (dist_root / rel_path).resolve()
        if candidate.is_relative_to(dist_root) and candidate.is_file():
            return FileResponse(candidate)

    index_file = dist_root / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return _error_json("frontend_not_built", "index.html missing in frontend/dist.", 404)


routes = [
    Route("/api/health", health_endpoint, methods=["GET"]),
    Route("/api/settings", settings_endpoint, methods=["GET"]),
    Route("/api/papers", papers_endpoint, methods=["GET"]),
    Route("/api/overview", overview_endpoint, methods=["GET"]),
    Route("/api/query", query_endpoint, methods=["POST"]),
    Route("/api/query/stream", query_stream_endpoint, methods=["POST"]),
]

if (FRONTEND_DIST_DIR / "assets").is_dir():
    routes.append(
        Mount("/assets", app=StaticFiles(directory=str(FRONTEND_DIST_DIR / "assets")), name="assets")
    )

routes.extend(
    [
        Route("/", spa_fallback_endpoint, methods=["GET"]),
        Route("/{path:path}", spa_fallback_endpoint, methods=["GET"]),
    ]
)

app = Starlette(routes=routes)
app.add_middleware(_SecurityHeadersMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)
