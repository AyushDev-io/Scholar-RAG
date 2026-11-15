"""Hybrid Retrieval combining Dense (Vector) and Sparse (BM25) search via Reciprocal Rank Fusion (RRF)."""
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from configs.config import get_settings
from configs.logger import setup_logger
from retrieval.bm25_retriever import BM25Retriever, get_bm25_retriever
from retrieval.dense_retriever import DenseRetriever, RetrievedChunk

logger = setup_logger("hybrid_retriever")


class HybridRetrievedChunk(RetrievedChunk):
    """Extension of RetrievedChunk including RRF fusion metadata."""
    rrf_score: float = 0.0
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None


def reciprocal_rank_fusion(
    dense_results: List[RetrievedChunk],
    sparse_results: List[RetrievedChunk],
    rrf_k: int = 60,
    top_k: int = 5
) -> List[RetrievedChunk]:
    """
    Combines dense and sparse ranked lists using standard Reciprocal Rank Fusion:
    RRF(d) = sum_{m in {dense, sparse}} (1 / (rrf_k + rank_m(d)))

    Deterministic tie-breaking: primary descending rrf_score, secondary ascending chunk_id.
    """
    candidates_map: Dict[str, Dict[str, Any]] = {}

    for rank, chunk in enumerate(dense_results, 1):
        cid = chunk.chunk_id
        if cid not in candidates_map:
            candidates_map[cid] = {
                "chunk": chunk,
                "dense_rank": rank,
                "sparse_rank": None,
                "dense_score": getattr(chunk, "similarity_score", None),
                "sparse_score": None,
                "rrf_score": 0.0
            }
        else:
            candidates_map[cid]["dense_rank"] = rank
            candidates_map[cid]["dense_score"] = getattr(chunk, "similarity_score", None)

        candidates_map[cid]["rrf_score"] += 1.0 / (rrf_k + rank)

    for rank, chunk in enumerate(sparse_results, 1):
        cid = chunk.chunk_id
        sparse_score = getattr(chunk, "bm25_score", getattr(chunk, "similarity_score", None))
        if cid not in candidates_map:
            candidates_map[cid] = {
                "chunk": chunk,
                "dense_rank": None,
                "sparse_rank": rank,
                "dense_score": None,
                "sparse_score": sparse_score,
                "rrf_score": 0.0
            }
        else:
            candidates_map[cid]["sparse_rank"] = rank
            candidates_map[cid]["sparse_score"] = sparse_score

        candidates_map[cid]["rrf_score"] += 1.0 / (rrf_k + rank)

    # Deterministic sorting: primary descending rrf_score, secondary ascending chunk_id
    ranked_candidates = list(candidates_map.values())
    ranked_candidates.sort(
        key=lambda x: (-x["rrf_score"], str(x["chunk"].chunk_id))
    )

    results: List[RetrievedChunk] = []
    for item in ranked_candidates[:top_k]:
        base_chunk = item["chunk"]
        chunk = HybridRetrievedChunk(
            chunk_id=base_chunk.chunk_id,
            arxiv_id=base_chunk.arxiv_id,
            title=base_chunk.title,
            authors=base_chunk.authors,
            section=base_chunk.section,
            page_start=base_chunk.page_start,
            page_end=base_chunk.page_end,
            chunk_index=base_chunk.chunk_index,
            text=base_chunk.text,
            similarity_score=round(float(item["rrf_score"]), 6),
            rrf_score=round(float(item["rrf_score"]), 6),
            dense_rank=item["dense_rank"],
            sparse_rank=item["sparse_rank"],
            dense_score=item["dense_score"],
            sparse_score=item["sparse_score"]
        )
        results.append(chunk)

    return results


# Backward-compatible alias
rrf_fuse = reciprocal_rank_fusion


class HybridRetriever:
    """
    Combines dense retrieval (embeddings) and sparse retrieval (BM25)
    using Reciprocal Rank Fusion (RRF):
        RRF_score(d) = sum(1.0 / (rrf_k + rank_i(d)))
    """

    def __init__(
        self,
        dense_retriever: Optional[DenseRetriever] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        rrf_k: int = 60,
        dense_candidates: int = 20,
        sparse_candidates: int = 20,
        top_k: int = 5
    ):
        settings = get_settings()
        self.dense_retriever = dense_retriever or DenseRetriever()
        self.bm25_retriever = bm25_retriever or get_bm25_retriever(
            vector_store=self.dense_retriever.vector_store
        )
        self.rrf_k = rrf_k
        self.dense_candidates = dense_candidates
        self.sparse_candidates = sparse_candidates
        self.top_k = top_k or settings.retrieval.top_k

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: str = "hybrid"
    ) -> List[RetrievedChunk]:
        """
        Unified retrieval entrypoint supporting:
        - 'hybrid': executes dense + sparse with RRF fusion
        - 'dense': delegates to dense_retriever
        - 'bm25': delegates to bm25_retriever
        - 'rerank': executes hybrid RRF followed by Cross-Encoder reranking
        """
        k = top_k or self.top_k

        if mode == "dense":
            return self.dense_retriever.retrieve(query, top_k=k)
        elif mode == "bm25":
            return self.bm25_retriever.retrieve(query, top_k=k)
        elif mode == "rerank":
            from retrieval.cross_encoder_reranker import get_cross_encoder_reranker
            reranker = get_cross_encoder_reranker()
            return reranker.retrieve(query, top_k=k)
        elif mode != "hybrid":
            raise ValueError(f"Unknown retrieval mode: '{mode}'. Must be 'hybrid', 'dense', 'bm25', or 'rerank'.")

        start_time = time.perf_counter()

        # 1. Fetch dense candidates
        dense_results = self.dense_retriever.retrieve(query, top_k=self.dense_candidates)

        # 2. Fetch sparse BM25 candidates
        sparse_results = self.bm25_retriever.retrieve(query, top_k=self.sparse_candidates)

        # 3. Fuse rankings via RRF
        results = reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
            rrf_k=self.rrf_k,
            top_k=k
        )

        duration = time.perf_counter() - start_time
        logger.info(
            f"Hybrid RRF retrieved {len(results)} chunks for query '{query[:40]}...' in {duration:.3f}s",
            extra={
                "operation": "hybrid_retrieve",
                "status": "success",
                "top_k": k,
                "dense_candidates": len(dense_results),
                "sparse_candidates": len(sparse_results)
            }
        )
        return results


_hybrid_instance: Optional[HybridRetriever] = None


def get_hybrid_retriever(reload: bool = False) -> HybridRetriever:
    """Singleton getter for HybridRetriever."""
    global _hybrid_instance
    if _hybrid_instance is None or reload:
        _hybrid_instance = HybridRetriever()
    return _hybrid_instance
