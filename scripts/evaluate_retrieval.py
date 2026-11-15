"""Comprehensive retrieval evaluation runner for ScholarRAG Phase 3B.
Evaluates BM25 and Hybrid RRF retrievers across the 75 frozen benchmark questions.
"""
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psutil
from retrieval.bm25_retriever import BM25Retriever
from retrieval.dense_retriever import DenseRetriever
from retrieval.hybrid_retriever import HybridRetriever


def compute_metrics_for_question(gold_chunk_ids: List[str], retrieved_chunk_ids: List[str]) -> Dict[str, Any]:
    """Computes recall@k, ndcg@k, mrr, complete_set@k for k in [1, 3, 5, 10]."""
    if not gold_chunk_ids:
        return {
            "relevance_ranks": [],
            "metrics": {
                f"recall@{k}": None for k in [1, 3, 5, 10]
            } | {
                "mrr": None
            } | {
                f"ndcg@{k}": None for k in [1, 3, 5, 10]
            } | {
                f"complete_set@{k}": None for k in [1, 3, 5, 10]
            }
        }

    gold_set = set(gold_chunk_ids)
    num_gold = len(gold_set)

    relevance_ranks = [
        rank for rank, cid in enumerate(retrieved_chunk_ids, 1)
        if cid in gold_set
    ]

    mrr = (1.0 / relevance_ranks[0]) if relevance_ranks else 0.0

    metrics = {"mrr": round(mrr, 4)}

    for k in [1, 3, 5, 10]:
        top_k_ids = retrieved_chunk_ids[:k]
        hits = len(set(top_k_ids) & gold_set)
        recall = hits / num_gold
        complete_set = 1.0 if gold_set.issubset(set(top_k_ids)) else 0.0

        # NDCG calculation
        dcg = sum(1.0 / math.log2(r + 1) for r in relevance_ranks if r <= k)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(num_gold, k) + 1))
        ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

        metrics[f"recall@{k}"] = round(recall, 4)
        metrics[f"ndcg@{k}"] = round(ndcg, 6)
        metrics[f"complete_set@{k}"] = round(complete_set, 4)

    return {
        "relevance_ranks": relevance_ranks,
        "metrics": metrics
    }


def aggregate_group_metrics(per_question_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes mean metrics across a subset of question results."""
    valid_results = [q for q in per_question_results if q["metrics"]["mrr"] is not None]
    if not valid_results:
        return {}

    n = len(valid_results)
    agg = {}
    for k in [1, 3, 5, 10]:
        agg[f"mean_recall@{k}"] = round(sum(q["metrics"][f"recall@{k}"] for q in valid_results) / n, 4)
        agg[f"mean_ndcg@{k}"] = round(sum(q["metrics"][f"ndcg@{k}"] for q in valid_results) / n, 4)
        agg[f"complete_evidence_set@{k}"] = round(sum(q["metrics"][f"complete_set@{k}"] for q in valid_results) / n, 4)

    agg["mean_mrr"] = round(sum(q["metrics"]["mrr"] for q in valid_results) / n, 4)
    return agg


def run_evaluation(mode: str, output_path: Path) -> Dict[str, Any]:
    """
    Runs full evaluation over all 75 questions in scholarrag_eval_v1.json.
    mode: 'bm25' or 'hybrid'
    """
    dataset_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    questions = dataset["questions"]
    print(f"\n=======================================================")
    print(f"Starting {mode.upper()} Evaluation over {len(questions)} Questions")
    print(f"=======================================================")

    init_start = time.perf_counter()
    if mode == "bm25":
        retriever = BM25Retriever()
        init_duration = time.perf_counter() - init_start
    elif mode == "hybrid":
        retriever = HybridRetriever(rrf_k=60, dense_candidates=20, sparse_candidates=20)
        init_duration = time.perf_counter() - init_start
    else:
        raise ValueError(f"Unknown evaluation mode: {mode}")

    per_question_results = []
    latencies = []

    for idx, q_item in enumerate(questions, 1):
        qid = q_item["question_id"]
        q_type = q_item["question_type"]
        q_text = q_item["question"]
        gold_chunks = q_item.get("relevant_chunk_ids", [])

        t0 = time.perf_counter()
        if mode == "bm25":
            chunks = retriever.retrieve(q_text, top_k=10)
        else:
            chunks = retriever.retrieve(q_text, top_k=10, mode="hybrid")
        t_elapsed = time.perf_counter() - t0

        latencies.append(t_elapsed)

        retrieved_ids = [c.chunk_id for c in chunks]
        scores = [round(float(c.similarity_score), 4) for c in chunks]
        sections = [c.section for c in chunks]

        metric_data = compute_metrics_for_question(gold_chunks, retrieved_ids)

        item_result = {
            "question_id": qid,
            "question_type": q_type,
            "question": q_text,
            "gold_chunk_ids": gold_chunks,
            "retrieved_chunk_ids": retrieved_ids,
            "similarity_scores": scores,
            "sections": sections,
            "latency_s": round(t_elapsed, 4),
            "relevance_ranks": metric_data["relevance_ranks"],
            "metrics": metric_data["metrics"]
        }

        # For hybrid, record extra fusion metadata
        if mode == "hybrid":
            item_result["rrf_scores"] = [getattr(c, "rrf_score", c.similarity_score) for c in chunks]
            item_result["dense_ranks"] = [getattr(c, "dense_rank", None) for c in chunks]
            item_result["sparse_ranks"] = [getattr(c, "sparse_rank", None) for c in chunks]

        per_question_results.append(item_result)

        if idx % 15 == 0 or idx == len(questions):
            print(f"  Processed [{idx}/{len(questions)}] - {qid} ({t_elapsed:.3f}s)")

    # Latency statistics
    cold_start_latency = latencies[0]
    warm_latencies = latencies[1:] if len(latencies) > 1 else latencies
    sorted_warm = sorted(warm_latencies)
    mean_warm = sum(warm_latencies) / len(warm_latencies)
    p50_latency = sorted_warm[len(sorted_warm) // 2]
    p95_idx = int(math.ceil(0.95 * len(sorted_warm))) - 1
    p95_latency = sorted_warm[min(p95_idx, len(sorted_warm) - 1)]

    # Group metrics
    answerable_res = [q for q in per_question_results if q["question_type"] in ["single_hop", "multi_chunk"]]
    single_hop_res = [q for q in per_question_results if q["question_type"] == "single_hop"]
    multi_chunk_res = [q for q in per_question_results if q["question_type"] == "multi_chunk"]
    unans_res = [q for q in per_question_results if q["question_type"] == "unanswerable"]

    answerable_top1_scores = [q["similarity_scores"][0] for q in answerable_res if q["similarity_scores"]]
    unans_top1_scores = [q["similarity_scores"][0] for q in unans_res if q["similarity_scores"]]

    unans_analysis = {
        "num_unanswerable": len(unans_res),
        "mean_top1_similarity": round(sum(unans_top1_scores) / len(unans_top1_scores), 4) if unans_top1_scores else 0.0,
        "min_top1_similarity": round(min(unans_top1_scores), 4) if unans_top1_scores else 0.0,
        "max_top1_similarity": round(max(unans_top1_scores), 4) if unans_top1_scores else 0.0,
        "answerable_mean_top1_similarity": round(sum(answerable_top1_scores) / len(answerable_top1_scores), 4) if answerable_top1_scores else 0.0,
        "score_overlap_note": (
            "BM25 term match scores on unanswerable queries"
            if mode == "bm25"
            else "Hybrid RRF scores fuse relative ranks rather than raw similarities; unanswerable queries with partial keyword hits can still achieve non-trivial RRF scores without abstention."
        )
    }

    summary_metrics = {
        "answerable_overall": aggregate_group_metrics(answerable_res),
        "single_hop_factual": aggregate_group_metrics(single_hop_res),
        "multi_chunk_synthesis": aggregate_group_metrics(multi_chunk_res),
        "unanswerable_analysis": unans_analysis
    }

    # Environment specs
    env_info = {
        "os": f"{platform.system()}-{platform.release()}-{platform.version()}",
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "retrieval_mode": mode,
        "excluded_sections": ["References"],
        "init_duration_s": round(init_duration, 4),
        "cold_start_latency_s": round(cold_start_latency, 4),
        "mean_warm_latency_s": round(mean_warm, 4),
        "p50_latency_s": round(p50_latency, 4),
        "p95_latency_s": round(p95_latency, 4),
        "min_latency_s": round(min(latencies), 4),
        "max_latency_s": round(max(latencies), 4)
    }

    if mode == "bm25":
        env_info["bm25_k1"] = 1.5
        env_info["bm25_b"] = 0.75
        env_info["total_chunks_indexed"] = len(retriever.chunk_ids)
    elif mode == "hybrid":
        env_info["embedding_model"] = "BAAI/bge-base-en-v1.5"
        env_info["embedding_dimension"] = 768
        env_info["dense_candidates"] = 20
        env_info["sparse_candidates"] = 20
        env_info["rrf_k"] = 60
        env_info["total_chunks_indexed"] = len(retriever.bm25_retriever.chunk_ids)

    output_data = {
        "benchmark_release": "scholarrag_eval_v1_frozen",
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": env_info,
        "summary_metrics": summary_metrics,
        "per_question_results": per_question_results
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\nCompleted {mode.upper()} evaluation. Results written to: {output_path}")
    print(f"Summary Metrics ({mode.upper()}):")
    print(f"  Answerable Overall Recall@5: {summary_metrics['answerable_overall']['mean_recall@5']:.4f}")
    print(f"  Answerable Overall MRR:      {summary_metrics['answerable_overall']['mean_mrr']:.4f}")
    print(f"  Multi-Chunk Recall@5:        {summary_metrics['multi_chunk_synthesis']['mean_recall@5']:.4f}")
    print(f"  Multi-Chunk Complete Set@5:  {summary_metrics['multi_chunk_synthesis']['complete_evidence_set@5']:.4f}")
    print(f"  Mean Warm Latency:           {mean_warm:.4f} s")
    print("-------------------------------------------------------")

    return output_data


if __name__ == "__main__":
    bm25_out = PROJECT_ROOT / "evaluation" / "results" / "bm25_retrieval_v1.json"
    hybrid_out = PROJECT_ROOT / "evaluation" / "results" / "hybrid_rrf_retrieval_v1.json"

    run_evaluation(mode="bm25", output_path=bm25_out)
    run_evaluation(mode="hybrid", output_path=hybrid_out)

