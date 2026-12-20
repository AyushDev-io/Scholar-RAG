"""Embedding module supporting local BAAI/bge-base-en-v1.5 and Cloudflare Workers AI REST API."""
import math
import os
import time
from typing import List, Optional, Union

import requests

from configs.config import get_settings
from configs.logger import OperationTimer, setup_logger

logger = setup_logger("embedder")
SentenceTransformer = None  # Lazily imported on local BGEEmbedder init; kept patchable for tests


def _get_sentence_transformer_cls():
    global SentenceTransformer
    if SentenceTransformer is None:
        from sentence_transformers import SentenceTransformer as _SentenceTransformer
        SentenceTransformer = _SentenceTransformer
    return SentenceTransformer


def _l2_normalize(vector: List[float]) -> List[float]:
    """L2-normalizes a vector using pure Python math (avoids numpy/torch dependency)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        return vector
    return [v / norm for v in vector]


class BGEEmbedder:
    """Wrapper around sentence-transformers BAAI/bge-base-en-v1.5."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: Optional[int] = None,
        normalize_embeddings: Optional[bool] = None,
        device: Optional[str] = None,
        query_instruction: Optional[str] = None,
    ):
        settings = get_settings()
        self.model_name = model_name or settings.embedding.model_name
        self.expected_dimension = dimension or settings.embedding.dimension
        self.batch_size = batch_size or settings.embedding.batch_size
        self.normalize_embeddings = (
            normalize_embeddings
            if normalize_embeddings is not None
            else settings.embedding.normalize_embeddings
        )
        self.device = device or settings.embedding.device
        self.query_instruction = (
            query_instruction
            if query_instruction is not None
            else settings.embedding.query_instruction
        )

        logger.info(
            f"Loading embedding model '{self.model_name}' on device '{self.device}'...",
            extra={"operation": "load_embedder", "status": "started"},
        )
        with OperationTimer(logger, "load_embedding_model"):
            st_cls = _get_sentence_transformer_cls()
            self.model = st_cls(self.model_name, device=self.device)
            # Ensure max_seq_length is 512 for BGE
            self.model.max_seq_length = 512

        # Verify dimension
        test_emb = self.model.encode(
            "test dimension", normalize_embeddings=self.normalize_embeddings
        )
        actual_dim = len(test_emb)
        if actual_dim != self.expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.expected_dimension}, got {actual_dim}"
            )
        self.dimension = actual_dim
        logger.info(f"Embedding model loaded successfully. Dimension verified: {self.dimension}")

    def embed_texts(self, texts: List[str], show_progress_bar: bool = False) -> List[List[float]]:
        """
        Embeds a batch of texts in configurable batch sizes with normalization.
        Safely truncates texts beyond model length.
        """
        if not texts:
            return []

        start_time = time.perf_counter()
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        duration = time.perf_counter() - start_time

        logger.info(
            f"Embedded {len(texts)} texts in {duration:.3f}s ({len(texts)/max(duration, 0.001):.1f} texts/sec)",
            extra={
                "operation": "embed_texts",
                "status": "success",
                "embedding_duration_s": round(duration, 4),
                "num_texts": len(texts),
            },
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Embeds a single search query, applying any configured query instruction prefix.
        """
        formatted_query = f"{self.query_instruction}{query}" if self.query_instruction else query
        emb = self.model.encode(
            formatted_query,
            normalize_embeddings=self.normalize_embeddings,
            convert_to_numpy=True,
        )
        return emb.tolist()


class CloudflareBGEEmbedder:
    """Lightweight REST embedder using Cloudflare Workers AI (@cf/baai/bge-base-en-v1.5)."""

    def __init__(
        self,
        account_id: Optional[str] = None,
        api_token: Optional[str] = None,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: Optional[int] = None,
        normalize_embeddings: Optional[bool] = None,
        query_instruction: Optional[str] = None,
        timeout_seconds: float = 15.0,
    ):
        settings = get_settings()
        cfg = settings.embedding
        self.account_id = (
            (account_id or cfg.account_id or os.getenv("CLOUDFLARE_ACCOUNT_ID", "")).strip()
        )
        self.api_token = (
            (api_token or cfg.api_token or os.getenv("CLOUDFLARE_API_TOKEN", "")).strip()
        )
        self.model_name = model_name or cfg.cf_model or "@cf/baai/bge-base-en-v1.5"
        self.dimension = dimension or cfg.dimension
        self.batch_size = batch_size or cfg.batch_size
        self.normalize_embeddings = (
            normalize_embeddings
            if normalize_embeddings is not None
            else cfg.normalize_embeddings
        )
        self.device = "cloudflare_api"
        self.query_instruction = (
            query_instruction if query_instruction is not None else cfg.query_instruction
        )
        self.timeout_seconds = timeout_seconds

        if not self.account_id or not self.api_token:
            raise RuntimeError(
                "Cloudflare Workers AI embedding credentials missing. "
                "Set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN."
            )

        self.endpoint = (
            f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}"
            f"/ai/run/{self.model_name}"
        )

    def embed_texts(self, texts: List[str], show_progress_bar: bool = False) -> List[List[float]]:
        """Embeds a batch of texts via Cloudflare Workers AI."""
        if not texts:
            return []

        all_vectors: List[List[float]] = []
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        start_time = time.perf_counter()

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = None
            for attempt in range(2):
                try:
                    resp = requests.post(
                        self.endpoint,
                        headers=headers,
                        json={"text": batch},
                        timeout=self.timeout_seconds,
                    )
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
                        time.sleep(1.0)
                        continue
                    break
                except (requests.exceptions.Timeout, requests.exceptions.ConnectionError):
                    if attempt == 0:
                        time.sleep(1.0)
                        continue
                    raise
            assert resp is not None
            if resp.status_code != 200:
                raise RuntimeError(
                    f"Cloudflare Workers AI error {resp.status_code}: {resp.text[:300]}"
                )

            payload = resp.json()
            if not payload.get("success", True):
                raise RuntimeError(f"Cloudflare Workers AI failure: {payload.get('errors')}")

            vectors = payload.get("result", {}).get("data") or []
            if len(vectors) != len(batch):
                raise RuntimeError(
                    f"Cloudflare embedding count mismatch: expected {len(batch)}, got {len(vectors)}"
                )

            for vec in vectors:
                float_vec = [float(x) for x in vec]
                if len(float_vec) != self.dimension:
                    raise ValueError(
                        f"Embedding dimension mismatch: expected {self.dimension}, got {len(float_vec)}"
                    )
                if self.normalize_embeddings:
                    float_vec = _l2_normalize(float_vec)
                all_vectors.append(float_vec)

        duration = time.perf_counter() - start_time
        logger.info(
            f"Cloudflare embedded {len(texts)} texts in {duration:.3f}s",
            extra={"operation": "cloudflare_embed_texts", "num_texts": len(texts)},
        )
        return all_vectors

    def embed_query(self, query: str) -> List[float]:
        """Embeds a single search query via Cloudflare Workers AI."""
        formatted_query = f"{self.query_instruction}{query}" if self.query_instruction else query
        return self.embed_texts([formatted_query])[0]


EmbedderType = Union[BGEEmbedder, CloudflareBGEEmbedder]
_embedder_instance: Optional[EmbedderType] = None


def get_embedder(reload: bool = False) -> EmbedderType:
    """Returns singleton embedder matching configured embedding.provider ('local' or 'cloudflare')."""
    global _embedder_instance
    if _embedder_instance is None or reload:
        provider = (get_settings().embedding.provider or "local").strip().lower()
        if provider == "cloudflare":
            _embedder_instance = CloudflareBGEEmbedder()
        elif provider == "local":
            _embedder_instance = BGEEmbedder()
        else:
            raise ValueError(
                f"Unsupported embedding provider '{provider}'. Expected 'local' or 'cloudflare'."
            )
    return _embedder_instance
