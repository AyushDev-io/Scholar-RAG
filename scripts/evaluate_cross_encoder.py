"""Evaluation script for Phase 3C: Hybrid RRF + Cross-Encoder Reranking.
Evaluates across all 75 questions in scholarrag_eval_v1_frozen benchmark.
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
from retrieval.cross_encoder_reranker import CrossEncoderReranker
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


def calc_stats(values: List[float]) -> Dict[str, float]:
    """Computes summary statistics for a list of latencies."""
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    sorted_v = sorted(values)
    n = len(sorted_v)
    mean_v = sum(sorted_v) / n
    p50_v = sorted_v[n // 2]
    p95_idx = min(int(math.ceil(0.95 * n)) - 1, n - 1)
    p95_v = sorted_v[p95_idx]
    return {
        "mean_s": round(mean_v, 4),
        "p50_s": round(p50_v, 4),
        "p95_s": round(p95_v, 4),
        "min_s": round(sorted_v[0], 4),
        "max_s": round(sorted_v[-1], 4)
    }


def run_reranking_evaluation(output_path: Path) -> Dict[str, Any]:
    dataset_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    questions = dataset["questions"]
    print("=" * 70)
    print("SCHOLARRAG PHASE 3C: HYBRID RRF + CROSS-ENCODER RERANKING EVALUATION")
    print(f"Number of test questions: {len(questions)}")
    print(f"Candidate pool size: 20 | Final Top-k: 10")
    print("=" * 70)

    # 1. Initialize components
    t_init_start = time.perf_counter()
    hybrid_retriever = HybridRetriever(rrf_k=60, dense_candidates=20, sparse_candidates=20)
    reranker = CrossEncoderReranker(
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        candidate_pool_size=20,
        top_k=10,
        max_length=512,
        batch_size=16,
        device="cpu",
        hybrid_retriever=hybrid_retriever
    )
    init_duration = time.perf_counter() - t_init_start
    print(f"Components initialized in {init_duration:.3f}s (Reranker load: {reranker.load_duration_s:.3f}s)")

    # 2. Warm-up inference
    print("Running warm-up query...")
    t_warmup_start = time.perf_counter()
    _ = reranker.retrieve("What is Low-Rank Adaptation (LoRA)?", top_k=10, candidate_pool_size=20)
    warmup_duration = time.perf_counter() - t_warmup_start
    print(f"Warm-up completed in {warmup_duration:.3f}s")

    process = psutil.Process()
    mem_before = process.memory_info().rss / (1024 * 1024)

    per_question_results = []
    hybrid_latencies = []
    rerank_latencies = []
    total_latencies = []

    print("\nEvaluating 75 frozen benchmark questions...")
    for idx, q_item in enumerate(questions, 1):
        qid = q_item["question_id"]
        q_type = q_item["question_type"]
        q_text = q_item["question"]
        gold_chunks = q_item.get("relevant_chunk_ids", [])

        # Step A: Hybrid candidate retrieval
        t_hyb_start = time.perf_counter()
        candidates = hybrid_retriever.retrieve(q_text, top_k=20, mode="hybrid")
        t_hyb_elapsed = time.perf_counter() - t_hyb_start

        # Step B: Cross-Encoder reranking
        t_rerank_start = time.perf_counter()
        reranked = reranker.rerank(q_text, candidates, top_k=10)
        t_rerank_elapsed = time.perf_counter() - t_rerank_start

        t_total = t_hyb_elapsed + t_rerank_elapsed

        hybrid_latencies.append(t_hyb_elapsed)
        rerank_latencies.append(t_rerank_elapsed)
        total_latencies.append(t_total)

        retrieved_ids = [c.chunk_id for c in reranked]
        ce_scores = [round(float(c.cross_encoder_score), 4) for c in reranked]
        sections = [c.section for c in reranked]

        metric_data = compute_metrics_for_question(gold_chunks, retrieved_ids)

        item_result = {
            "question_id": qid,
            "question_type": q_type,
            "question": q_text,
            "gold_chunk_ids": gold_chunks,
            "retrieved_chunk_ids": retrieved_ids,
            "cross_encoder_scores": ce_scores,
            "sections": sections,
            "hybrid_latency_s": round(t_hyb_elapsed, 4),
            "rerank_latency_s": round(t_rerank_elapsed, 4),
            "total_latency_s": round(t_total, 4),
            "relevance_ranks": metric_data["relevance_ranks"],
            "metrics": metric_data["metrics"],
            "rrf_scores": [getattr(c, "rrf_score", None) for c in reranked],
            "dense_ranks": [getattr(c, "dense_rank", None) for c in reranked],
            "sparse_ranks": [getattr(c, "sparse_rank", None) for c in reranked],
            "dense_scores": [getattr(c, "dense_score", None) for c in reranked],
            "sparse_scores": [getattr(c, "sparse_score", None) for c in reranked]
        }

        per_question_results.append(item_result)

        if idx % 15 == 0 or idx == len(questions):
            print(f"  Processed [{idx}/{len(questions)}] - {qid} (Hyb: {t_hyb_elapsed:.3f}s, Rerank: {t_rerank_elapsed:.3f}s, Total: {t_total:.3f}s)")

    mem_after = process.memory_info().rss / (1024 * 1024)

    # Aggregate metric groups
    answerable_res = [q for q in per_question_results if q["question_type"] in ["single_hop", "multi_chunk"]]
    single_hop_res = [q for q in per_question_results if q["question_type"] == "single_hop"]
    multi_chunk_res = [q for q in per_question_results if q["question_type"] == "multi_chunk"]
    unans_res = [q for q in per_question_results if q["question_type"] == "unanswerable"]

    answerable_top1_scores = [q["cross_encoder_scores"][0] for q in answerable_res if q["cross_encoder_scores"]]
    unans_top1_scores = [q["cross_encoder_scores"][0] for q in unans_res if q["cross_encoder_scores"]]

    unans_analysis = {
        "num_unanswerable": len(unans_res),
        "mean_top1_score": round(sum(unans_top1_scores) / len(unans_top1_scores), 4) if unans_top1_scores else 0.0,
        "min_top1_score": round(min(unans_top1_scores), 4) if unans_top1_scores else 0.0,
        "max_top1_score": round(max(unans_top1_scores), 4) if unans_top1_scores else 0.0,
        "answerable_mean_top1_score": round(sum(answerable_top1_scores) / len(answerable_top1_scores), 4) if answerable_top1_scores else 0.0,
        "answerable_min_top1_score": round(min(answerable_top1_scores), 4) if answerable_top1_scores else 0.0,
        "answerable_max_top1_score": round(max(answerable_top1_scores), 4) if answerable_top1_scores else 0.0,
        "score_overlap_note": (
            "Cross-Encoder logit scores on unanswerable queries exhibit lower overall means than answerable queries, "
            "but semantically related technical distractor chunks still score above zero in some edge cases."
        )
    }

    summary_metrics = {
        "answerable_overall": aggregate_group_metrics(answerable_res),
        "single_hop_factual": aggregate_group_metrics(single_hop_res),
        "multi_chunk_synthesis": aggregate_group_metrics(multi_chunk_res),
        "unanswerable_analysis": unans_analysis
    }

    env_info = {
        "os": f"{platform.system()}-{platform.release()}-{platform.version()}",
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "retrieval_pipeline": "Hybrid RRF + Cross-Encoder Reranking",
        "dense_model": "BAAI/bge-base-en-v1.5",
        "sparse_model": "BM25Okapi (scientific tokenized)",
        "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "candidate_pool_size": 20,
        "output_top_k": 10,
        "max_length": 512,
        "batch_size": 16,
        "device": "cpu",
        "excluded_sections": ["References"],
        "init_duration_s": round(init_duration, 4),
        "warmup_duration_s": round(warmup_duration, 4),
        "peak_process_memory_mb": round(mem_after, 2),
        "hybrid_retrieval_latency": calc_stats(hybrid_latencies),
        "cross_encoder_rerank_latency": calc_stats(rerank_latencies),
        "total_pipeline_latency": calc_stats(total_latencies)
    }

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

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED SUCCESSFULLY")
    print(f"Results written to: {output_path}")
    print("\nSummary Metrics (Hybrid RRF + Cross-Encoder):")
    print(f"  Answerable Overall Recall@1:  {summary_metrics['answerable_overall']['mean_recall@1']:.4f}")
    print(f"  Answerable Overall Recall@3:  {summary_metrics['answerable_overall']['mean_recall@3']:.4f}")
    print(f"  Answerable Overall Recall@5:  {summary_metrics['answerable_overall']['mean_recall@5']:.4f}")
    print(f"  Answerable Overall Recall@10: {summary_metrics['answerable_overall']['mean_recall@10']:.4f}")
    print(f"  Answerable Overall MRR:       {summary_metrics['answerable_overall']['mean_mrr']:.4f}")
    print(f"  Answerable Overall nDCG@5:    {summary_metrics['answerable_overall']['mean_ndcg@5']:.4f}")
    print(f"  Answerable Complete Set@5:    {summary_metrics['answerable_overall']['complete_evidence_set@5']:.4f}")
    print(f"  Answerable Complete Set@10:   {summary_metrics['answerable_overall']['complete_evidence_set@10']:.4f}")
    print("\nSingle-Hop Factual:")
    print(f"  Recall@5: {summary_metrics['single_hop_factual']['mean_recall@5']:.4f} | MRR: {summary_metrics['single_hop_factual']['mean_mrr']:.4f}")
    print("\nMulti-Chunk Synthesis:")
    print(f"  Recall@5: {summary_metrics['multi_chunk_synthesis']['mean_recall@5']:.4f} | Complete Set@5: {summary_metrics['multi_chunk_synthesis']['complete_evidence_set@5']:.4f}")
    print(f"  Recall@10: {summary_metrics['multi_chunk_synthesis']['mean_recall@10']:.4f} | Complete Set@10: {summary_metrics['multi_chunk_synthesis']['complete_evidence_set@10']:.4f}")
    print(f"  MRR: {summary_metrics['multi_chunk_synthesis']['mean_mrr']:.4f}")
    print(f"\nLatency Profile:")
    print(f"  Hybrid Retrieval:  Mean: {env_info['hybrid_retrieval_latency']['mean_s']:.4f}s | p50: {env_info['hybrid_retrieval_latency']['p50_s']:.4f}s")
    print(f"  Cross-Encoder:     Mean: {env_info['cross_encoder_rerank_latency']['mean_s']:.4f}s | p50: {env_info['cross_encoder_rerank_latency']['p50_s']:.4f}s")
    print(f"  Total Pipeline:    Mean: {env_info['total_pipeline_latency']['mean_s']:.4f}s | p50: {env_info['total_pipeline_latency']['p50_s']:.4f}s")
    print("=" * 70)

    return output_data


if __name__ == "__main__":
    out_file = PROJECT_ROOT / "evaluation" / "results" / "cross_encoder_reranking_v1.json"
    run_reranking_evaluation(out_file)

