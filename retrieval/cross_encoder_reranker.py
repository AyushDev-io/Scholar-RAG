"""Cross-Encoder Reranker for ScholarRAG (Phase 3C).
Reranks candidates retrieved by Hybrid RRF using joint query-passage cross-attention.
"""
import time
from typing import Any, Dict, List, Optional, Tuple

from sentence_transformers import CrossEncoder

from configs.config import get_settings
from configs.logger import setup_logger
from retrieval.dense_retriever import RetrievedChunk
from retrieval.hybrid_retriever import HybridRetrievedChunk, HybridRetriever, get_hybrid_retriever

logger = setup_logger("cross_encoder_reranker")


class RerankedRetrievedChunk(HybridRetrievedChunk):
    """Extension of HybridRetrievedChunk including Cross-Encoder scoring and reranked position."""
    cross_encoder_score: float = 0.0
    reranked_rank: Optional[int] = None


class CrossEncoderReranker:
    """
    Reranks candidates using a pretrained CrossEncoder model.
    Takes candidate passages from hybrid RRF and applies joint cross-attention scoring.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        max_length: Optional[int] = None,
        batch_size: Optional[int] = None,
        device: Optional[str] = None,
        hybrid_retriever: Optional[HybridRetriever] = None,
        candidate_pool_size: Optional[int] = None,
        top_k: Optional[int] = None,
        lazy_load: bool = False,
        model: Optional[CrossEncoder] = None
    ):
        settings = get_settings()
        cfg = getattr(settings, "reranker", None)

        self.model_name = model_name or (cfg.model_name if cfg else "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self.max_length = max_length or (cfg.max_length if cfg else 512)
        self.batch_size = batch_size or (cfg.batch_size if cfg else 16)
        self.device = device or (cfg.device if cfg else "cpu")
        self.candidate_pool_size = candidate_pool_size or (cfg.candidate_pool_size if cfg else 20)
        self.top_k = top_k or (cfg.top_k if cfg else 10)
        self.hybrid_retriever = hybrid_retriever or get_hybrid_retriever()

        self._model: Optional[CrossEncoder] = model
        self.load_duration_s: float = 0.0

        if not lazy_load and self._model is None:
            self._load_model()

    def _load_model(self) -> None:
        """Loads and caches the CrossEncoder model on the configured device."""
        if self._model is not None:
            return

        start_time = time.perf_counter()
        logger.info(f"Loading CrossEncoder model '{self.model_name}' on device '{self.device}'...")
        self._model = CrossEncoder(
            self.model_name,
            max_length=self.max_length,
            device=self.device
        )
        self.load_duration_s = time.perf_counter() - start_time
        logger.info(f"CrossEncoder model loaded successfully in {self.load_duration_s:.3f}s")

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            self._load_model()
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        top_k: Optional[int] = None
    ) -> List[RerankedRetrievedChunk]:
        """
        Reranks a list of candidate chunks for a query using cross-encoder scoring.
        Applies deterministic tie-breaking on (-cross_encoder_score, chunk_id).
        Does not mutate the candidate objects in place.
        """
        k = top_k or self.top_k

        if not query or not query.strip() or not candidates:
            return []

        start_time = time.perf_counter()

        # Construct (query, text) pairs
        pairs = [(query.strip(), c.text or "") for c in candidates]

        # Score pairs with cross-encoder
        raw_scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        # Convert numpy floats/scalars to native python floats
        scores = [float(s) for s in raw_scores]

        # Create reranked chunk instances without mutating inputs
        scored_candidates: List[RerankedRetrievedChunk] = []
        for orig, ce_score in zip(candidates, scores):
            chunk = RerankedRetrievedChunk(
                chunk_id=orig.chunk_id,
                arxiv_id=orig.arxiv_id,
                title=orig.title,
                authors=orig.authors,
                section=orig.section,
                page_start=orig.page_start,
                page_end=orig.page_end,
                chunk_index=orig.chunk_index,
                text=orig.text,
                similarity_score=round(ce_score, 4),
                rrf_score=getattr(orig, "rrf_score", 0.0),
                dense_rank=getattr(orig, "dense_rank", None),
                sparse_rank=getattr(orig, "sparse_rank", None),
                dense_score=getattr(orig, "dense_score", None),
                sparse_score=getattr(orig, "sparse_score", None),
                cross_encoder_score=round(ce_score, 4),
                reranked_rank=None
            )
            scored_candidates.append(chunk)

        # Deterministic sorting: descending by cross-encoder score, ascending by chunk_id
        scored_candidates.sort(
            key=lambda x: (-x.cross_encoder_score, str(x.chunk_id))
        )

        # Assign reranked_rank (1-based)
        for rank, c in enumerate(scored_candidates, 1):
            c.reranked_rank = rank

        reranked_results = scored_candidates[:k]
        duration = time.perf_counter() - start_time

        logger.info(
            f"Reranked {len(candidates)} candidates down to {len(reranked_results)} for query '{query[:40]}...' in {duration:.3f}s",
            extra={
                "operation": "cross_encoder_rerank",
                "candidate_count": len(candidates),
                "top_k": k,
                "duration_s": round(duration, 4)
            }
        )

        return reranked_results

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        candidate_pool_size: Optional[int] = None
    ) -> List[RerankedRetrievedChunk]:
        """
        End-to-end retrieve and rerank:
        1. Fetches top candidates from Hybrid RRF retriever.
        2. Reranks candidates using Cross-Encoder.
        3. Returns top-k reranked results.
        """
        pool_size = candidate_pool_size or self.candidate_pool_size
        candidates = self.hybrid_retriever.retrieve(
            query,
            top_k=pool_size,
            mode="hybrid"
        )
        return self.rerank(query, candidates, top_k=top_k or self.top_k)


_reranker_instance: Optional[CrossEncoderReranker] = None


def get_cross_encoder_reranker(reload: bool = False) -> CrossEncoderReranker:
    """Singleton getter for CrossEncoderReranker."""
    global _reranker_instance
    if _reranker_instance is None or reload:
        _reranker_instance = CrossEncoderReranker()
    return _reranker_instance


# Backward-compatible alias
get_reranker = get_cross_encoder_reranker

