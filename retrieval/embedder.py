"""Embedding module using BAAI/bge-base-en-v1.5 with CPU optimization."""
import time
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from configs.config import get_settings
from configs.logger import setup_logger, OperationTimer

logger = setup_logger("embedder")


class BGEEmbedder:
    """Wrapper around sentence-transformers BAAI/bge-base-en-v1.5."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        dimension: Optional[int] = None,
        batch_size: Optional[int] = None,
        normalize_embeddings: Optional[bool] = None,
        device: Optional[str] = None,
        query_instruction: Optional[str] = None
    ):
        settings = get_settings()
        self.model_name = model_name or settings.embedding.model_name
        self.expected_dimension = dimension or settings.embedding.dimension
        self.batch_size = batch_size or settings.embedding.batch_size
        self.normalize_embeddings = (
            normalize_embeddings if normalize_embeddings is not None
            else settings.embedding.normalize_embeddings
        )
        self.device = device or settings.embedding.device
        self.query_instruction = (
            query_instruction if query_instruction is not None
            else settings.embedding.query_instruction
        )

        logger.info(
            f"Loading embedding model '{self.model_name}' on device '{self.device}'...",
            extra={"operation": "load_embedder", "status": "started"}
        )
        with OperationTimer(logger, "load_embedding_model"):
            self.model = SentenceTransformer(self.model_name, device=self.device)
            # Ensure max_seq_length is 512 for BGE
            self.model.max_seq_length = 512

        # Verify dimension
        test_emb = self.model.encode("test dimension", normalize_embeddings=self.normalize_embeddings)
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
            convert_to_numpy=True
        )
        duration = time.perf_counter() - start_time

        logger.info(
            f"Embedded {len(texts)} texts in {duration:.3f}s ({len(texts)/max(duration, 0.001):.1f} texts/sec)",
            extra={
                "operation": "embed_texts",
                "status": "success",
                "embedding_duration_s": round(duration, 4),
                "num_texts": len(texts)
            }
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
            convert_to_numpy=True
        )
        return emb.tolist()


_embedder_instance: Optional[BGEEmbedder] = None


def get_embedder(reload: bool = False) -> BGEEmbedder:
    """Returns singleton instance of BGEEmbedder to avoid reloading model."""
    global _embedder_instance
    if _embedder_instance is None or reload:
        _embedder_instance = BGEEmbedder()
    return _embedder_instance

