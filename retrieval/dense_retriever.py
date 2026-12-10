"""Dense retriever executing embedding search against vector store."""
import time
from typing import Any, Dict, List, Optional
from pydantic import BaseModel

from configs.config import get_settings
from configs.logger import setup_logger
from retrieval.embedder import BGEEmbedder, get_embedder
from retrieval.vector_store import VectorStoreInterface, QdrantVectorStore

logger = setup_logger("dense_retriever")


class RetrievedChunk(BaseModel):
    """Structured representation of a retrieved context chunk."""
    chunk_id: str
    arxiv_id: str
    title: str
    authors: List[str]
    section: str
    page_start: int
    page_end: int
    chunk_index: int
    text: str
    similarity_score: float

    @classmethod
    def from_payload(
        cls,
        payload: Dict[str, Any],
        score: float = 0.0,
        **extra: Any
    ) -> "RetrievedChunk":
        """Builds a chunk (or subclass) from a vector store / corpus payload dict."""
        return cls(
            chunk_id=payload.get("chunk_id", ""),
            arxiv_id=payload.get("arxiv_id", ""),
            title=payload.get("title", ""),
            authors=payload.get("authors", []),
            section=payload.get("section", "unknown"),
            page_start=payload.get("page_start", 1),
            page_end=payload.get("page_end", 1),
            chunk_index=payload.get("chunk_index", 0),
            text=payload.get("text", ""),
            similarity_score=round(float(score), 4),
            **extra
        )

    @classmethod
    def from_search_result(cls, result: Dict[str, Any]) -> "RetrievedChunk":
        return cls.from_payload(
            result.get("payload", {}),
            score=float(result.get("score", 0.0)),
        )

    @classmethod
    def from_chunk(cls, base: "RetrievedChunk", **overrides: Any) -> "RetrievedChunk":
        """Creates a new chunk (or subclass) copying base fields with overrides."""
        data = {
            "chunk_id": base.chunk_id,
            "arxiv_id": base.arxiv_id,
            "title": base.title,
            "authors": base.authors,
            "section": base.section,
            "page_start": base.page_start,
            "page_end": base.page_end,
            "chunk_index": base.chunk_index,
            "text": base.text,
            "similarity_score": base.similarity_score,
        }
        data.update(overrides)
        return cls(**data)


class DenseRetriever:
    """Orchestrates query encoding and similarity search."""

    def __init__(
        self,
        embedder: Optional[BGEEmbedder] = None,
        vector_store: Optional[VectorStoreInterface] = None,
        top_k: Optional[int] = None,
        similarity_threshold: Optional[float] = None,
        exclude_sections: Optional[List[str]] = None
    ):
        settings = get_settings()
        self.embedder = embedder or get_embedder()
        self.vector_store = vector_store or QdrantVectorStore(vector_size=self.embedder.dimension)
        self.top_k = top_k or settings.retrieval.top_k
        self.similarity_threshold = (
            similarity_threshold if similarity_threshold is not None
            else settings.retrieval.similarity_threshold
        )
        self.exclude_sections = (
            exclude_sections if exclude_sections is not None
            else getattr(settings.retrieval, "exclude_sections", ["References"])
        )

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        exclude_sections: Optional[List[str]] = None
    ) -> List[RetrievedChunk]:
        """
        Encodes the query and searches the vector store for top_k most similar chunks.
        """
        k = top_k or self.top_k
        if not query.strip():
            logger.warning("Empty query received by retriever.")
            return []

        excluded = exclude_sections if exclude_sections is not None else self.exclude_sections
        start_time = time.perf_counter()

        # 1. Encode query
        query_vector = self.embedder.embed_query(query)

        # 2. Search vector store
        raw_results = self.vector_store.search(
            query_vector=query_vector,
            top_k=k,
            score_threshold=self.similarity_threshold if self.similarity_threshold > 0.0 else None,
            exclude_sections=excluded
        )

        duration = time.perf_counter() - start_time

        # 3. Format results
        retrieved_chunks = [RetrievedChunk.from_search_result(r) for r in raw_results]

        logger.info(
            f"Retrieved {len(retrieved_chunks)} chunks for query '{query[:50]}' in {duration:.3f}s",
            extra={
                "operation": "dense_retrieval",
                "status": "success",
                "retrieval_duration_s": round(duration, 4),
                "top_k": k,
                "num_retrieved": len(retrieved_chunks)
            }
        )

        return retrieved_chunks

