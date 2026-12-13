"""Shared retrieval evaluation metrics, latency statistics, and hybrid pool helpers.

Consolidates common metric calculation, group aggregation, latency summaries,
and timed hybrid (Dense + BM25 + RRF) retrieval across the ablation and reliability
evaluation runners.
"""
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from retrieval.bm25_retriever import BM25Retriever, get_bm25_retriever
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.dense_retriever import RetrievedChunk
from retrieval.embedder import BGEEmbedder
from retrieval.hybrid_retriever import reciprocal_rank_fusion
from retrieval.vector_store import QdrantVectorStore


def compute_metrics_for_question(
    gold_chunk_ids: List[str],
    retrieved_chunk_ids: List[str],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """Computes relevance ranks, MRR, recall@k, ndcg@k, and complete_set@k."""
    if not gold_chunk_ids:
        return {
            "relevance_ranks": [],
            "metrics": {
                **{f"recall@{k}": None for k in ks},
                "mrr": None,
                **{f"ndcg@{k}": None for k in ks},
                **{f"complete_set@{k}": None for k in ks},
            },
        }

    gold_set = set(gold_chunk_ids)
    num_gold = len(gold_set)
    relevance_ranks = [
        rank for rank, cid in enumerate(retrieved_chunk_ids, 1)
        if cid in gold_set
    ]

    mrr = (1.0 / relevance_ranks[0]) if relevance_ranks else 0.0
    metrics: Dict[str, Any] = {"mrr": round(mrr, 4)}

    for k in ks:
        top_k_ids = retrieved_chunk_ids[:k]
        top_k_set = set(top_k_ids)
        recall = len(top_k_set & gold_set) / num_gold
        complete_set = 1.0 if gold_set.issubset(top_k_set) else 0.0

        dcg = sum(1.0 / math.log2(r + 1) for r in relevance_ranks if r <= k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(num_gold, k) + 1))
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

        metrics[f"recall@{k}"] = round(recall, 4)
        metrics[f"ndcg@{k}"] = round(ndcg, 6)
        metrics[f"complete_set@{k}"] = round(complete_set, 4)

    return {
        "relevance_ranks": relevance_ranks,
        "metrics": metrics,
    }


def compute_retrieval_metrics(
    gold_chunk_ids: List[str],
    retrieved_chunk_ids: List[str],
) -> Dict[str, Any]:
    """Computes fixed@5/@10 and adaptive effective retrieval metrics."""
    if not gold_chunk_ids:
        return {
            "mrr": None,
            "recall@5": None,
            "recall@10": None,
            "complete_set@5": None,
            "complete_set@10": None,
            "ndcg@10": None,
            "effective_recall": None,
            "effective_complete_set": None,
        }

    base = compute_metrics_for_question(gold_chunk_ids, retrieved_chunk_ids, ks=(5, 10))["metrics"]
    gold_set = set(gold_chunk_ids)
    retrieved_set = set(retrieved_chunk_ids)

    return {
        "mrr": base["mrr"],
        "recall@5": base["recall@5"],
        "recall@10": base["recall@10"],
        "complete_set@5": base["complete_set@5"],
        "complete_set@10": base["complete_set@10"],
        "ndcg@10": base["ndcg@10"],
        "effective_recall": round(len(retrieved_set & gold_set) / len(gold_set), 4),
        "effective_complete_set": round(1.0 if gold_set.issubset(retrieved_set) else 0.0, 4),
    }


def aggregate_group_metrics(
    per_question_results: List[Dict[str, Any]],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> Dict[str, Any]:
    """Computes macro-averaged metrics across answerable question results."""
    valid_results = [q for q in per_question_results if q["metrics"]["mrr"] is not None]
    if not valid_results:
        return {}

    n = len(valid_results)
    agg: Dict[str, Any] = {}
    for k in ks:
        agg[f"mean_recall@{k}"] = round(sum(q["metrics"][f"recall@{k}"] for q in valid_results) / n, 4)
        agg[f"mean_ndcg@{k}"] = round(sum(q["metrics"][f"ndcg@{k}"] for q in valid_results) / n, 4)
        agg[f"complete_evidence_set@{k}"] = round(sum(q["metrics"][f"complete_set@{k}"] for q in valid_results) / n, 4)

    agg["mean_mrr"] = round(sum(q["metrics"]["mrr"] for q in valid_results) / n, 4)
    return agg


def aggregate_retrieval_group(group_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates retrieval metrics including adaptive effective coverage."""
    valid = [q for q in group_results if q["metrics"]["mrr"] is not None]
    if not valid:
        return {}

    base = aggregate_group_metrics(valid, ks=(5, 10))
    n = len(valid)
    return {
        "mean_mrr": base["mean_mrr"],
        "mean_recall@5": base["mean_recall@5"],
        "mean_recall@10": base["mean_recall@10"],
        "complete_evidence_set@5": base["complete_evidence_set@5"],
        "complete_evidence_set@10": base["complete_evidence_set@10"],
        "effective_recall": round(sum(q["metrics"]["effective_recall"] for q in valid) / n, 4),
        "effective_complete_evidence_set": round(sum(q["metrics"]["effective_complete_set"] for q in valid) / n, 4),
        "mean_ndcg@10": base["mean_ndcg@10"],
    }


def _p95_sorted(sorted_values: List[float]) -> float:
    n = len(sorted_values)
    p95_idx = min(int(math.ceil(0.95 * n)) - 1, n - 1)
    return sorted_values[p95_idx]


def calc_stats(values: List[float]) -> Dict[str, float]:
    """Computes summary statistics (mean, p50, p95, min, max in seconds and ms)."""
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    sorted_v = sorted(values)
    n = len(sorted_v)
    mean_v = sum(sorted_v) / n
    p50_v = sorted_v[n // 2]
    p95_v = _p95_sorted(sorted_v)
    return {
        "mean_s": round(mean_v, 4),
        "p50_s": round(p50_v, 4),
        "p95_s": round(p95_v, 4),
        "min_s": round(sorted_v[0], 4),
        "max_s": round(sorted_v[-1], 4),
        "mean_ms": round(mean_v * 1000, 2),
        "p50_ms": round(p50_v * 1000, 2),
        "p95_ms": round(p95_v * 1000, 2),
        "min_ms": round(sorted_v[0] * 1000, 2),
        "max_ms": round(sorted_v[-1] * 1000, 2),
    }


def calc_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    """Computes summary statistics (mean, median, p95, min, max) for millisecond latencies."""
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    sorted_v = sorted(latencies_ms)
    return {
        "mean_ms": round(float(np.mean(sorted_v)), 2),
        "median_ms": round(float(np.median(sorted_v)), 2),
        "p95_ms": round(_p95_sorted(sorted_v), 2),
        "min_ms": round(sorted_v[0], 2),
        "max_ms": round(sorted_v[-1], 2),
    }


def run_hybrid_pool(
    effective_query: str,
    raw_query: str,
    embedder: BGEEmbedder,
    vector_store: QdrantVectorStore,
    bm25_retriever: BM25Retriever,
    pool_size: int,
    top_k: int,
) -> Tuple[List[RetrievedChunk], List[RetrievedChunk], List[RetrievedChunk], Dict[str, float]]:
    """Executes dense + BM25 search and RRF fusion with per-stage timings in seconds."""
    t0 = time.perf_counter()
    query_vector = embedder.embed_query(effective_query)
    t_embed = time.perf_counter() - t0

    t1 = time.perf_counter()
    dense_raw = vector_store.search(
        query_vector=query_vector,
        top_k=pool_size,
        score_threshold=None,
        exclude_sections=["References"],
    )
    t_dense_search = time.perf_counter() - t1
    dense_chunks = [RetrievedChunk.from_search_result(r) for r in dense_raw]

    t2 = time.perf_counter()
    sparse_chunks = bm25_retriever.retrieve(raw_query, top_k=pool_size)
    t_bm25 = time.perf_counter() - t2

    t3 = time.perf_counter()
    fused_chunks = reciprocal_rank_fusion(
        dense_results=dense_chunks,
        sparse_results=sparse_chunks,
        rrf_k=60,
        top_k=top_k,
    )
    t_fusion = time.perf_counter() - t3

    timings_s = {
        "embed": t_embed,
        "dense_search": t_dense_search,
        "bm25": t_bm25,
        "fusion": t_fusion,
    }
    return fused_chunks, dense_chunks, sparse_chunks, timings_s


def initialize_eval_components(
    query_instruction_warmup: Optional[str] = None,
) -> Tuple[BGEEmbedder, QdrantVectorStore, BM25Retriever, CrossEncoderReranker, Dict[str, float]]:
    """Loads and warms up retrieval + reranking components with per-component load timings."""
    t_load_start = time.perf_counter()

    t0 = time.perf_counter()
    embedder = BGEEmbedder(query_instruction="")
    t_embedder_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    vector_store = QdrantVectorStore(vector_size=embedder.dimension)
    t_vector_store_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    bm25_retriever = get_bm25_retriever(vector_store=vector_store)
    t_bm25_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu",
    )
    t_reranker_load = time.perf_counter() - t0
    total_load_duration = time.perf_counter() - t_load_start

    # Warmup
    _ = embedder.embed_query("warmup query")
    if query_instruction_warmup:
        _ = embedder.embed_query(query_instruction_warmup + "warmup query")
    _ = vector_store.search(embedder.embed_query("warmup"), top_k=5)
    _ = bm25_retriever.retrieve("warmup", top_k=5)
    _ = reranker.model.predict([("query", "passage text")])

    load_times = {
        "embedder": round(t_embedder_load, 4),
        "vector_store": round(t_vector_store_load, 4),
        "bm25": round(t_bm25_load, 4),
        "cross_encoder": round(t_reranker_load, 4),
        "total_init": round(total_load_duration, 4),
    }
    return embedder, vector_store, bm25_retriever, reranker, load_times
