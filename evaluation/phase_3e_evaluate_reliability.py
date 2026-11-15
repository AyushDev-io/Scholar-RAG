"""Phase 3E: Main Reliability, Abstention, and Robustness Evaluation Runner.
Evaluates the 75 frozen benchmark questions using the frozen calibrated thresholds.
Generates comprehensive distribution metrics, abstention confusion matrices, and adaptive retrieval performance.
"""
import copy
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import psutil

from configs.config import get_settings
from retrieval.bm25_retriever import BM25Retriever, get_bm25_retriever
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from retrieval.embedder import BGEEmbedder
from retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from retrieval.vector_store import QdrantVectorStore


def compute_roc_auc(y_true: List[int], y_score: List[float]) -> float:
    """Wilcoxon-Mann-Whitney ROC-AUC."""
    pos = [s for y, s in zip(y_true, y_score) if y == 1]
    neg = [s for y, s in zip(y_true, y_score) if y == 0]
    if not pos or not neg:
        return 0.5
    ranks = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                ranks += 1.0
            elif p == n:
                ranks += 0.5
    return round(ranks / (len(pos) * len(neg)), 4)


def compute_pr_auc(y_true: List[int], y_score: List[float]) -> float:
    """Precision-Recall AUC (Positive Class: Answerable = 1)."""
    order = sorted(range(len(y_score)), key=lambda i: y_score[i], reverse=True)
    y_sorted = [y_true[i] for i in order]
    tp, fp = 0, 0
    total_pos = sum(y_true)
    if total_pos == 0:
        return 0.0
    precisions = []
    recalls = []
    for y in y_sorted:
        if y == 1:
            tp += 1
        else:
            fp += 1
        precisions.append(tp / (tp + fp))
        recalls.append(tp / total_pos)
    auc = 0.0
    prev_r = 0.0
    for p, r in zip(precisions, recalls):
        auc += p * (r - prev_r)
        prev_r = r
    return round(auc, 4)


def compute_distribution_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": round(float(np.mean(values)), 4),
        "median": round(float(np.median(values)), 4),
        "std": round(float(np.std(values)), 4),
        "min": round(float(np.min(values)), 4),
        "max": round(float(np.max(values)), 4)
    }


def compute_confusion_matrix(y_true: List[int], y_score: List[float], threshold: float) -> Dict[str, Any]:
    ta, fr, tr, fa = 0, 0, 0, 0
    for y, s in zip(y_true, y_score):
        accepted = (s >= threshold)
        if y == 1:
            if accepted:
                ta += 1
            else:
                fr += 1
        else:
            if accepted:
                fa += 1
            else:
                tr += 1

    n_ans = ta + fr
    n_unans = tr + fa
    total = n_ans + n_unans

    tar = (ta / n_ans) if n_ans > 0 else 0.0
    frr = (fr / n_ans) if n_ans > 0 else 0.0
    trr = (tr / n_unans) if n_unans > 0 else 0.0
    far = (fa / n_unans) if n_unans > 0 else 0.0

    balanced_acc = (tar + trr) / 2.0
    unans_prec = (tr / (tr + fr)) if (tr + fr) > 0 else 0.0
    unans_rec = trr
    unans_f1 = (2 * unans_prec * unans_rec / (unans_prec + unans_rec)) if (unans_prec + unans_rec) > 0 else 0.0

    coverage = (ta + fa) / total if total > 0 else 0.0
    selective_risk = (fa / (ta + fa)) if (ta + fa) > 0 else 0.0

    return {
        "threshold": round(threshold, 4),
        "counts": {"TA": ta, "FR": fr, "TR": tr, "FA": fa, "total": total},
        "rates": {
            "TAR": round(tar, 4),
            "FRR": round(frr, 4),
            "TRR": round(trr, 4),
            "FAR": round(far, 4),
            "balanced_accuracy": round(balanced_acc, 4),
            "unanswerable_precision": round(unans_prec, 4),
            "unanswerable_recall": round(unans_rec, 4),
            "unanswerable_f1": round(unans_f1, 4),
            "coverage": round(coverage, 4),
            "selective_risk": round(selective_risk, 4)
        }
    }


def compute_retrieval_metrics(gold_chunk_ids: List[str], retrieved_chunk_ids: List[str]) -> Dict[str, Any]:
    if not gold_chunk_ids:
        return {
            "mrr": None,
            "recall@5": None,
            "recall@10": None,
            "complete_set@5": None,
            "complete_set@10": None,
            "ndcg@10": None,
            "effective_recall": None,
            "effective_complete_set": None
        }

    gold_set = set(gold_chunk_ids)
    num_gold = len(gold_set)
    k_actual = len(retrieved_chunk_ids)

    relevance_ranks = [rank for rank, cid in enumerate(retrieved_chunk_ids, 1) if cid in gold_set]
    mrr = (1.0 / relevance_ranks[0]) if relevance_ranks else 0.0

    # Metrics at 5
    top5 = retrieved_chunk_ids[:5]
    hits5 = len(set(top5) & gold_set)
    rec5 = hits5 / num_gold
    comp5 = 1.0 if gold_set.issubset(set(top5)) else 0.0

    # Metrics at 10
    top10 = retrieved_chunk_ids[:10]
    hits10 = len(set(top10) & gold_set)
    rec10 = hits10 / num_gold
    comp10 = 1.0 if gold_set.issubset(set(top10)) else 0.0

    # Effective metrics for the actual returned count (adaptive)
    eff_hits = len(set(retrieved_chunk_ids) & gold_set)
    eff_rec = eff_hits / num_gold
    eff_comp = 1.0 if gold_set.issubset(set(retrieved_chunk_ids)) else 0.0

    # NDCG@10
    dcg = sum(1.0 / math.log2(r + 1) for r in relevance_ranks if r <= 10)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(num_gold, 10) + 1))
    ndcg10 = (dcg / idcg) if idcg > 0.0 else 0.0

    return {
        "mrr": round(mrr, 4),
        "recall@5": round(rec5, 4),
        "recall@10": round(rec10, 4),
        "complete_set@5": round(comp5, 4),
        "complete_set@10": round(comp10, 4),
        "ndcg@10": round(ndcg10, 6),
        "effective_recall": round(eff_rec, 4),
        "effective_complete_set": round(eff_comp, 4)
    }


def aggregate_retrieval_group(group_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [q for q in group_results if q["metrics"]["mrr"] is not None]
    if not valid:
        return {}
    n = len(valid)
    return {
        "mean_mrr": round(sum(q["metrics"]["mrr"] for q in valid) / n, 4),
        "mean_recall@5": round(sum(q["metrics"]["recall@5"] for q in valid) / n, 4),
        "mean_recall@10": round(sum(q["metrics"]["recall@10"] for q in valid) / n, 4),
        "complete_evidence_set@5": round(sum(q["metrics"]["complete_set@5"] for q in valid) / n, 4),
        "complete_evidence_set@10": round(sum(q["metrics"]["complete_set@10"] for q in valid) / n, 4),
        "effective_recall": round(sum(q["metrics"]["effective_recall"] for q in valid) / n, 4),
        "effective_complete_evidence_set": round(sum(q["metrics"]["effective_complete_set"] for q in valid) / n, 4),
        "mean_ndcg@10": round(sum(q["metrics"]["ndcg@10"] for q in valid) / n, 4)
    }


def calc_latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    sorted_v = sorted(latencies_ms)
    n = len(sorted_v)
    p95_idx = min(int(math.ceil(0.95 * n)) - 1, n - 1)
    return {
        "mean_ms": round(float(np.mean(sorted_v)), 2),
        "median_ms": round(float(np.median(sorted_v)), 2),
        "p95_ms": round(sorted_v[p95_idx], 2),
        "min_ms": round(sorted_v[0], 2),
        "max_ms": round(sorted_v[-1], 2)
    }


def run_evaluation():
    bench_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    calib_params_path = PROJECT_ROOT / "evaluation" / "results" / "phase_3e_calibration_frozen_params.json"

    with open(bench_path, "r", encoding="utf-8") as f:
        bench_data = json.load(f)

    with open(calib_params_path, "r", encoding="utf-8") as f:
        calib_params = json.load(f)

    questions = bench_data["questions"]
    frozen_thresholds = calib_params["abstention_thresholds"]
    policy_a_params = calib_params["adaptive_policy_a_fast"]
    policy_b_params = calib_params["adaptive_policy_b_ce"]

    print("=" * 70)
    print("SCHOLARRAG PHASE 3E: RETRIEVAL RELIABILITY & ROBUSTNESS EVALUATION")
    print(f"Total frozen benchmark questions: {len(questions)}")
    print(f"Frozen Calibration Thresholds: {frozen_thresholds}")
    print("=" * 70)

    # 1. Initialize components
    process = psutil.Process()
    mem_before = process.memory_info().rss / (1024 * 1024)

    t0 = time.perf_counter()
    embedder = BGEEmbedder(query_instruction="")
    t_emb_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    vector_store = QdrantVectorStore(vector_size=embedder.dimension)
    t_vs_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    bm25 = get_bm25_retriever(vector_store=vector_store)
    t_bm25_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    t_ce_load = time.perf_counter() - t0

    mem_after_load = process.memory_info().rss / (1024 * 1024)

    # Warmup
    _ = embedder.embed_query("warmup query")
    _ = vector_store.search(embedder.embed_query("warmup"), top_k=5)
    _ = bm25.retrieve("warmup", top_k=5)
    _ = reranker.model.predict([("query", "passage text")])

    # Per-question signal and policy tracking
    per_question_results = []
    
    # 5 Signals
    dense_scores = []
    bm25_scores = []
    rrf_scores = []
    ce_top1_scores = []
    ce_margin_scores = []
    y_true = []

    # Policy evaluations:
    # 1. fixed_top5
    # 2. fixed_top10
    # 3. adaptive_policy_a (fast)
    # 4. adaptive_policy_b (ce)
    policy_outputs = {
        "fixed_top5": {"q_res": [], "latencies_ms": [], "chunks_returned": []},
        "fixed_top10": {"q_res": [], "latencies_ms": [], "chunks_returned": []},
        "adaptive_policy_a_fast": {"q_res": [], "latencies_ms": [], "chunks_returned": [], "routed_k5": 0, "routed_k10": 0},
        "adaptive_policy_b_ce": {"q_res": [], "latencies_ms": [], "chunks_returned": [], "routed_k5": 0, "routed_k10": 0}
    }

    # Granular component latencies across queries (in ms)
    component_latencies = {
        "dense_embed_ms": [],
        "dense_search_ms": [],
        "bm25_search_ms": [],
        "rrf_fusion_ms": [],
        "ce_inference_ms": []
    }

    print("\nExecuting evaluation on frozen benchmark...")
    for idx, q_item in enumerate(questions, 1):
        qid = q_item["question_id"]
        q_type = q_item["question_type"]
        q_text = q_item["question"]
        gold_chunks = q_item.get("relevant_chunk_ids", [])
        is_ans = 1 if q_type in ["single_hop", "multi_chunk"] else 0
        y_true.append(is_ans)

        # Step 1: Dense Retrieval
        t_start = time.perf_counter()
        q_vec = embedder.embed_query(q_text)
        t_embed = (time.perf_counter() - t_start) * 1000

        t_start = time.perf_counter()
        dense_raw = vector_store.search(q_vec, top_k=20, score_threshold=None, exclude_sections=["References"])
        t_dense_search = (time.perf_counter() - t_start) * 1000
        dense_chunks = [RetrievedChunk.from_search_result(r) for r in dense_raw]
        s_dense = dense_chunks[0].similarity_score if dense_chunks else 0.0

        # Step 2: BM25 Retrieval
        t_start = time.perf_counter()
        sparse_chunks = bm25.retrieve(q_text, top_k=20)
        t_bm25 = (time.perf_counter() - t_start) * 1000
        s_bm25 = getattr(sparse_chunks[0], "bm25_score", 0.0) if sparse_chunks else 0.0

        # Step 3: Hybrid RRF Fusion
        t_start = time.perf_counter()
        fused = reciprocal_rank_fusion(dense_chunks, sparse_chunks, rrf_k=60, top_k=20)
        t_fusion = (time.perf_counter() - t_start) * 1000
        s_rrf = getattr(fused[0], "rrf_score", 0.0) if fused else 0.0

        top1_dense_rank = getattr(fused[0], "dense_rank", 20) or 20
        top1_sparse_rank = getattr(fused[0], "sparse_rank", 20) or 20
        rank_spread = abs(top1_dense_rank - top1_sparse_rank)

        # Step 4: Cross-Encoder Reranking
        t_start = time.perf_counter()
        ce_reranked = reranker.rerank(q_text, fused[:20], top_k=10)
        t_ce = (time.perf_counter() - t_start) * 1000

        s_ce1 = getattr(ce_reranked[0], "cross_encoder_score", -10.0) if len(ce_reranked) > 0 else -10.0
        s_ce2 = getattr(ce_reranked[1], "cross_encoder_score", -10.0) if len(ce_reranked) > 1 else -10.0
        s_ce3 = getattr(ce_reranked[2], "cross_encoder_score", -10.0) if len(ce_reranked) > 2 else -10.0
        s_margin = s_ce1 - s_ce2
        s_decay = s_ce1 - s_ce3

        # Track signals
        dense_scores.append(s_dense)
        bm25_scores.append(s_bm25)
        rrf_scores.append(s_rrf)
        ce_top1_scores.append(s_ce1)
        ce_margin_scores.append(s_margin)

        # Track latencies
        component_latencies["dense_embed_ms"].append(t_embed)
        component_latencies["dense_search_ms"].append(t_dense_search)
        component_latencies["bm25_search_ms"].append(t_bm25)
        component_latencies["rrf_fusion_ms"].append(t_fusion)
        component_latencies["ce_inference_ms"].append(t_ce)

        # Hybrid pipeline latency (Fast)
        t_fast_total = t_embed + t_dense_search + t_bm25 + t_fusion
        # CE pipeline latency
        t_ce_total = t_fast_total + t_ce

        # Evaluate Policies:
        # Policy 1: Fixed Top-5 Hybrid RRF
        c_top5 = fused[:5]
        ids_top5 = [c.chunk_id for c in c_top5]
        m_top5 = compute_retrieval_metrics(gold_chunks, ids_top5)
        policy_outputs["fixed_top5"]["q_res"].append({"metrics": m_top5})
        policy_outputs["fixed_top5"]["latencies_ms"].append(t_fast_total)
        policy_outputs["fixed_top5"]["chunks_returned"].append(5)

        # Policy 2: Fixed Top-10 Hybrid RRF
        c_top10 = fused[:10]
        ids_top10 = [c.chunk_id for c in c_top10]
        m_top10 = compute_retrieval_metrics(gold_chunks, ids_top10)
        policy_outputs["fixed_top10"]["q_res"].append({"metrics": m_top10})
        policy_outputs["fixed_top10"]["latencies_ms"].append(t_fast_total)
        policy_outputs["fixed_top10"]["chunks_returned"].append(10)

        # Policy 3: Adaptive Policy A (Fast - No CE)
        # Condition: s_dense >= 0.839 and rank_spread <= 2 -> Top 5, else Top 10
        if s_dense >= policy_a_params["dense_sim_threshold"] and rank_spread <= policy_a_params["max_rank_spread"]:
            k_a = 5
            c_a = fused[:5]
            policy_outputs["adaptive_policy_a_fast"]["routed_k5"] += 1
        else:
            k_a = 10
            c_a = fused[:10]
            policy_outputs["adaptive_policy_a_fast"]["routed_k10"] += 1
        ids_a = [c.chunk_id for c in c_a]
        m_a = compute_retrieval_metrics(gold_chunks, ids_a)
        policy_outputs["adaptive_policy_a_fast"]["q_res"].append({"metrics": m_a})
        policy_outputs["adaptive_policy_a_fast"]["latencies_ms"].append(t_fast_total)
        policy_outputs["adaptive_policy_a_fast"]["chunks_returned"].append(k_a)

        # Policy 4: Adaptive Policy B (Cross-Encoder)
        # Condition: (s_ce1 - s_ce3) > 2.0 -> Top 5, else Top 10
        if s_decay > policy_b_params["ce_decay_threshold"]:
            k_b = 5
            c_b = ce_reranked[:5]
            policy_outputs["adaptive_policy_b_ce"]["routed_k5"] += 1
        else:
            k_b = 10
            c_b = ce_reranked[:10]
            policy_outputs["adaptive_policy_b_ce"]["routed_k10"] += 1
        ids_b = [c.chunk_id for c in c_b]
        m_b = compute_retrieval_metrics(gold_chunks, ids_b)
        policy_outputs["adaptive_policy_b_ce"]["q_res"].append({"metrics": m_b})
        policy_outputs["adaptive_policy_b_ce"]["latencies_ms"].append(t_ce_total)
        policy_outputs["adaptive_policy_b_ce"]["chunks_returned"].append(k_b)

        # Abstention Decisions under frozen thresholds
        decisions = {
            "dense_cosine": bool(s_dense >= frozen_thresholds["dense_cosine"]),
            "bm25": bool(s_bm25 >= frozen_thresholds["bm25"]),
            "hybrid_rrf": bool(s_rrf >= frozen_thresholds["hybrid_rrf"]),
            "ce_top1": bool(s_ce1 >= frozen_thresholds["ce_top1"]),
            "ce_margin": bool(s_margin >= frozen_thresholds["ce_margin"])
        }

        q_record = {
            "question_id": qid,
            "question_type": q_type,
            "question": q_text,
            "is_answerable": is_ans,
            "gold_chunk_ids": gold_chunks,
            "signals": {
                "dense_cosine": round(float(s_dense), 4),
                "bm25": round(float(s_bm25), 4),
                "hybrid_rrf": round(float(s_rrf), 6),
                "ce_top1": round(float(s_ce1), 4),
                "ce_margin": round(float(s_margin), 4),
                "ce_decay": round(float(s_decay), 4),
                "rank_spread": rank_spread
            },
            "abstention_decisions": decisions,
            "adaptive_routing": {
                "policy_a_k": k_a,
                "policy_b_k": k_b
            },
            "retrieved_chunk_ids": {
                "hybrid_top10": ids_top10,
                "ce_top10": [c.chunk_id for c in ce_reranked[:10]]
            },
            "top10_metrics": m_top10
        }
        per_question_results.append(q_record)

        if idx % 15 == 0 or idx == len(questions):
            print(f"  Processed [{idx}/{len(questions)}] - {qid}")

    mem_end = process.memory_info().rss / (1024 * 1024)

    # 1. Five Signal Distribution Analysis
    signal_dict = {
        "dense_cosine": dense_scores,
        "bm25": bm25_scores,
        "hybrid_rrf": rrf_scores,
        "ce_top1": ce_top1_scores,
        "ce_margin": ce_margin_scores
    }

    five_signal_analysis = {}
    abstention_results = {}

    for sig_name, scores in signal_dict.items():
        ans_sc = [scores[i] for i, y in enumerate(y_true) if y == 1]
        unans_sc = [scores[i] for i, y in enumerate(y_true) if y == 0]

        roc = compute_roc_auc(y_true, scores)
        prauc = compute_pr_auc(y_true, scores)

        five_signal_analysis[sig_name] = {
            "roc_auc": roc,
            "pr_auc_answerable": prauc,
            "answerable_distribution": compute_distribution_stats(ans_sc),
            "unanswerable_distribution": compute_distribution_stats(unans_sc),
            "overlap_range": [
                round(float(min(ans_sc)), 4),
                round(float(max(unans_sc)), 4)
            ],
            "overlap_notes": "Overlap exists" if max(unans_sc) >= min(ans_sc) else "Separable"
        }

        # Abstention on frozen threshold
        th = frozen_thresholds[sig_name]
        cm = compute_confusion_matrix(y_true, scores, th)
        abstention_results[sig_name] = cm

    # 2. Adaptive Retrieval Aggregations
    adaptive_comparison = {}
    for p_name, p_data in policy_outputs.items():
        ans_q = [p_data["q_res"][i] for i, y in enumerate(y_true) if y == 1]
        single_q = [p_data["q_res"][i] for i, q in enumerate(questions) if q["question_type"] == "single_hop"]
        multi_q = [p_data["q_res"][i] for i, q in enumerate(questions) if q["question_type"] == "multi_chunk"]

        avg_chunks = round(float(np.mean(p_data["chunks_returned"])), 2)
        total_q = len(questions)

        route_stats = {}
        if "routed_k5" in p_data:
            route_stats = {
                "routed_top5_count": p_data["routed_k5"],
                "routed_top5_pct": round(p_data["routed_k5"] / total_q * 100, 2),
                "routed_top10_count": p_data["routed_k10"],
                "routed_top10_pct": round(p_data["routed_k10"] / total_q * 100, 2)
            }

        adaptive_comparison[p_name] = {
            "average_returned_chunks": avg_chunks,
            "routing_breakdown": route_stats,
            "latency": calc_latency_stats(p_data["latencies_ms"]),
            "answerable_overall": aggregate_retrieval_group(ans_q),
            "single_hop_factual": aggregate_retrieval_group(single_q),
            "multi_chunk_synthesis": aggregate_retrieval_group(multi_q)
        }

    # Summary environment and latency
    env_summary = {
        "os": f"{platform.system()}-{platform.release()}-{platform.version()}",
        "python_version": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True),
        "peak_process_memory_mb": round(mem_end, 2),
        "model_loading_overhead_s": {
            "bge_embedder": round(t_emb_load, 4),
            "vector_store": round(t_vs_load, 4),
            "bm25_index": round(t_bm25_load, 4),
            "cross_encoder": round(t_ce_load, 4)
        },
        "component_latency_profile_ms": {
            k: calc_latency_stats(v) for k, v in component_latencies.items()
        }
    }

    final_results = {
        "benchmark": "scholarrag_eval_v1_frozen",
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "frozen_calibration_thresholds": frozen_thresholds,
        "environment": env_summary,
        "five_signal_reliability_analysis": five_signal_analysis,
        "abstention_evaluation": abstention_results,
        "adaptive_retrieval_comparison": adaptive_comparison
    }

    # Save deliverables
    out_dir = PROJECT_ROOT / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_file = out_dir / "phase_3e_reliability_results.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    per_q_file = out_dir / "phase_3e_per_question_results.json"
    with open(per_q_file, "w", encoding="utf-8") as f:
        json.dump(per_question_results, f, indent=2)

    print("\n" + "=" * 70)
    print("PHASE 3E EVALUATION COMPLETED SUCCESSFULLY")
    print(f"Results written to: {summary_file}")
    print(f"Per-question records written to: {per_q_file}")
    print("=" * 70)

    # Print summary highlights
    print("\nAbstention Evaluation (on Frozen Benchmark with Calibration Thresholds):")
    for sig, res in abstention_results.items():
        cnt = res["counts"]
        rt = res["rates"]
        print(f"  {sig:<15} (tau={res['threshold']}): TA={cnt['TA']}, FR={cnt['FR']}, TR={cnt['TR']}, FA={cnt['FA']} | "
              f"TAR={rt['TAR']:.4f}, TRR={rt['TRR']:.4f}, BalAcc={rt['balanced_accuracy']:.4f}, Risk={rt['selective_risk']:.4f}")

    print("\nAdaptive Retrieval Comparison:")
    for pol, res in adaptive_comparison.items():
        ans = res["answerable_overall"]
        lat = res["latency"]
        print(f"  {pol:<25}: AvgChunks={res['average_returned_chunks']} | "
              f"CompSet={ans.get('effective_complete_evidence_set', 0):.4f} | "
              f"MRR={ans.get('mean_mrr', 0):.4f} | Median Latency={lat['median_ms']:.2f}ms")


if __name__ == "__main__":
    run_evaluation()

