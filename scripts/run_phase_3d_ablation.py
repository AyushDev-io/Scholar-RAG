"""Phase 3D: Controlled Retrieval Ablation & Performance Optimization Runner.
Executes Experiments A, B, C, D across the 75 frozen benchmark questions in scholarrag_eval_v1.
Balances retrieval quality, complete evidence coverage, latency, and memory consumption.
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

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psutil
from configs.config import get_settings
from retrieval.bm25_retriever import BM25Retriever, get_bm25_retriever
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from retrieval.embedder import BGEEmbedder
from retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from retrieval.vector_store import QdrantVectorStore

BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def compute_metrics_for_question(
    gold_chunk_ids: List[str],
    retrieved_chunk_ids: List[str],
    ks: List[int] = [1, 3, 5, 10]
) -> Dict[str, Any]:
    """Computes recall@k, ndcg@k, mrr, complete_set@k for specified cutoffs."""
    if not gold_chunk_ids:
        return {
            "relevance_ranks": [],
            "metrics": {
                **{f"recall@{k}": None for k in ks},
                "mrr": None,
                **{f"ndcg@{k}": None for k in ks},
                **{f"complete_set@{k}": None for k in ks}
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

    for k in ks:
        top_k_ids = retrieved_chunk_ids[:k]
        hits = len(set(top_k_ids) & gold_set)
        recall = hits / num_gold
        complete_set = 1.0 if gold_set.issubset(set(top_k_ids)) else 0.0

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


def aggregate_group_metrics(
    per_question_results: List[Dict[str, Any]],
    ks: List[int] = [1, 3, 5, 10]
) -> Dict[str, Any]:
    """Computes mean metrics across a subset of question results."""
    valid_results = [q for q in per_question_results if q["metrics"]["mrr"] is not None]
    if not valid_results:
        return {}

    n = len(valid_results)
    agg = {}
    for k in ks:
        agg[f"mean_recall@{k}"] = round(sum(q["metrics"][f"recall@{k}"] for q in valid_results) / n, 4)
        agg[f"mean_ndcg@{k}"] = round(sum(q["metrics"][f"ndcg@{k}"] for q in valid_results) / n, 4)
        agg[f"complete_evidence_set@{k}"] = round(sum(q["metrics"][f"complete_set@{k}"] for q in valid_results) / n, 4)

    agg["mean_mrr"] = round(sum(q["metrics"]["mrr"] for q in valid_results) / n, 4)
    return agg


def calc_stats(values: List[float]) -> Dict[str, float]:
    """Computes summary statistics (mean, p50, p95, min, max in seconds and ms)."""
    if not values:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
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
        "max_s": round(sorted_v[-1], 4),
        "mean_ms": round(mean_v * 1000, 2),
        "p50_ms": round(p50_v * 1000, 2),
        "p95_ms": round(p95_v * 1000, 2),
        "min_ms": round(sorted_v[0] * 1000, 2),
        "max_ms": round(sorted_v[-1] * 1000, 2)
    }


def analyze_unanswerable(per_question_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyzes top-1 score distribution for unanswerable vs answerable queries."""
    ans_res = [q for q in per_question_results if q["question_type"] in ["single_hop", "multi_chunk"]]
    unans_res = [q for q in per_question_results if q["question_type"] == "unanswerable"]

    def extract_top1(res_list):
        scores = []
        for q in res_list:
            if q.get("top_scores") and len(q["top_scores"]) > 0:
                scores.append(float(q["top_scores"][0]))
        return scores

    ans_top1 = extract_top1(ans_res)
    unans_top1 = extract_top1(unans_res)

    return {
        "num_unanswerable": len(unans_res),
        "mean_top1_score": round(sum(unans_top1) / len(unans_top1), 4) if unans_top1 else 0.0,
        "min_top1_score": round(min(unans_top1), 4) if unans_top1 else 0.0,
        "max_top1_score": round(max(unans_top1), 4) if unans_top1 else 0.0,
        "answerable_mean_top1_score": round(sum(ans_top1) / len(ans_top1), 4) if ans_top1 else 0.0,
        "answerable_min_top1_score": round(min(ans_top1), 4) if ans_top1 else 0.0,
        "answerable_max_top1_score": round(max(ans_top1), 4) if ans_top1 else 0.0
    }


def run_single_configuration(
    config_name: str,
    questions: List[Dict[str, Any]],
    embedder: BGEEmbedder,
    vector_store: QdrantVectorStore,
    bm25_retriever: BM25Retriever,
    reranker: CrossEncoderReranker,
    strategy: str,              # 'dense', 'bm25', 'hybrid', 'hybrid_rerank'
    use_query_instruction: bool,
    ce_candidate_pool: int,      # 10 or 20 (for hybrid_rerank)
    output_k: int                # 5 or 10
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Runs a single ablation configuration across all questions with granular timing."""
    print(f"\n--- Running: {config_name} ---")
    print(f"    Strategy: {strategy} | Instruction: {use_query_instruction} | Pool: {ce_candidate_pool} | Top-k: {output_k}")

    # Latency tracking arrays
    t_embed_list = []
    t_dense_search_list = []
    t_bm25_list = []
    t_fusion_list = []
    t_rerank_list = []
    t_total_list = []

    per_q_results = []

    for idx, q_item in enumerate(questions, 1):
        qid = q_item["question_id"]
        q_type = q_item["question_type"]
        q_text = q_item["question"]
        gold_chunks = q_item.get("relevant_chunk_ids", [])

        # Format query if instruction is enabled
        effective_query = (BGE_INSTRUCTION + q_text) if use_query_instruction else q_text

        t_start_total = time.perf_counter()

        retrieved_chunks = []
        top_scores = []
        t_embed = 0.0
        t_dense_search = 0.0
        t_bm25 = 0.0
        t_fusion = 0.0
        t_rerank = 0.0

        if strategy == "dense":
            # 1. Embed query
            t0 = time.perf_counter()
            query_vector = embedder.embed_query(effective_query)
            t_embed = time.perf_counter() - t0

            # 2. Vector search
            t1 = time.perf_counter()
            raw_results = vector_store.search(
                query_vector=query_vector,
                top_k=output_k,
                score_threshold=None,
                exclude_sections=["References"]
            )
            t_dense_search = time.perf_counter() - t1
            retrieved_chunks = [RetrievedChunk.from_search_result(r) for r in raw_results]
            top_scores = [c.similarity_score for c in retrieved_chunks]

        elif strategy == "bm25":
            # BM25 search
            t0 = time.perf_counter()
            retrieved_chunks = bm25_retriever.retrieve(
                q_text, # BM25 uses raw natural language text without embedding instruction
                top_k=output_k
            )
            t_bm25 = time.perf_counter() - t0
            top_scores = [getattr(c, "bm25_score", 0.0) for c in retrieved_chunks]

        elif strategy == "hybrid":
            # Dense candidates (fetch 20 for fusion)
            t0 = time.perf_counter()
            query_vector = embedder.embed_query(effective_query)
            t_embed = time.perf_counter() - t0

            t1 = time.perf_counter()
            dense_raw = vector_store.search(
                query_vector=query_vector,
                top_k=20,
                score_threshold=None,
                exclude_sections=["References"]
            )
            t_dense_search = time.perf_counter() - t1
            dense_chunks = [RetrievedChunk.from_search_result(r) for r in dense_raw]

            # BM25 candidates (fetch 20 for fusion)
            t2 = time.perf_counter()
            sparse_chunks = bm25_retriever.retrieve(q_text, top_k=20)
            t_bm25 = time.perf_counter() - t2

            # RRF Fusion
            t3 = time.perf_counter()
            retrieved_chunks = reciprocal_rank_fusion(
                dense_results=dense_chunks,
                sparse_results=sparse_chunks,
                rrf_k=60,
                top_k=output_k
            )
            t_fusion = time.perf_counter() - t3
            top_scores = [getattr(c, "rrf_score", 0.0) for c in retrieved_chunks]

        elif strategy == "hybrid_rerank":
            # Hybrid retrieval with ce_candidate_pool candidates
            t0 = time.perf_counter()
            query_vector = embedder.embed_query(effective_query)
            t_embed = time.perf_counter() - t0

            t1 = time.perf_counter()
            dense_raw = vector_store.search(
                query_vector=query_vector,
                top_k=ce_candidate_pool,
                score_threshold=None,
                exclude_sections=["References"]
            )
            t_dense_search = time.perf_counter() - t1
            dense_chunks = [RetrievedChunk.from_search_result(r) for r in dense_raw]

            t2 = time.perf_counter()
            sparse_chunks = bm25_retriever.retrieve(q_text, top_k=ce_candidate_pool)
            t_bm25 = time.perf_counter() - t2

            t3 = time.perf_counter()
            fusion_candidates = reciprocal_rank_fusion(
                dense_results=dense_chunks,
                sparse_results=sparse_chunks,
                rrf_k=60,
                top_k=ce_candidate_pool
            )
            t_fusion = time.perf_counter() - t3

            # Cross-Encoder Reranking
            t4 = time.perf_counter()
            reranked_chunks = reranker.rerank(q_text, fusion_candidates, top_k=output_k)
            t_rerank = time.perf_counter() - t4

            retrieved_chunks = reranked_chunks
            top_scores = [getattr(c, "cross_encoder_score", 0.0) for c in retrieved_chunks]

        else:
            raise ValueError(f"Unknown strategy: {strategy}")

        t_total = time.perf_counter() - t_start_total

        t_embed_list.append(t_embed)
        t_dense_search_list.append(t_dense_search)
        t_bm25_list.append(t_bm25)
        t_fusion_list.append(t_fusion)
        t_rerank_list.append(t_rerank)
        t_total_list.append(t_total)

        retrieved_ids = [c.chunk_id for c in retrieved_chunks]
        metric_data = compute_metrics_for_question(gold_chunks, retrieved_ids, ks=[1, 3, 5, 10])

        q_res = {
            "config_name": config_name,
            "question_id": qid,
            "question_type": q_type,
            "question": q_text,
            "gold_chunk_ids": gold_chunks,
            "retrieved_chunk_ids": retrieved_ids,
            "top_scores": [round(float(s), 4) for s in top_scores],
            "latencies_s": {
                "t_embed": round(t_embed, 4),
                "t_dense_search": round(t_dense_search, 4),
                "t_bm25": round(t_bm25, 4),
                "t_fusion": round(t_fusion, 4),
                "t_rerank": round(t_rerank, 4),
                "t_total": round(t_total, 4)
            },
            "relevance_ranks": metric_data["relevance_ranks"],
            "metrics": metric_data["metrics"]
        }
        per_q_results.append(q_res)

    # Aggregations
    ans_res = [q for q in per_q_results if q["question_type"] in ["single_hop", "multi_chunk"]]
    single_res = [q for q in per_q_results if q["question_type"] == "single_hop"]
    multi_res = [q for q in per_q_results if q["question_type"] == "multi_chunk"]

    summary = {
        "config_name": config_name,
        "strategy": strategy,
        "query_instruction_enabled": use_query_instruction,
        "ce_candidate_pool": ce_candidate_pool if "rerank" in strategy else None,
        "output_top_k": output_k,
        "latencies": {
            "query_embedding": calc_stats(t_embed_list),
            "dense_search": calc_stats(t_dense_search_list),
            "bm25_search": calc_stats(t_bm25_list),
            "rrf_fusion": calc_stats(t_fusion_list),
            "cross_encoder_rerank": calc_stats(t_rerank_list),
            "total_pipeline": calc_stats(t_total_list)
        },
        "answerable_overall": aggregate_group_metrics(ans_res),
        "single_hop_factual": aggregate_group_metrics(single_res),
        "multi_chunk_synthesis": aggregate_group_metrics(multi_res),
        "unanswerable_analysis": analyze_unanswerable(per_q_results)
    }

    print(f"    -> CompleteSet@5: {summary['answerable_overall'].get('complete_evidence_set@5', 0.0):.4f} | "
          f"CompleteSet@10: {summary['answerable_overall'].get('complete_evidence_set@10', 0.0):.4f} | "
          f"MRR: {summary['answerable_overall'].get('mean_mrr', 0.0):.4f} | "
          f"Total P50 Latency: {summary['latencies']['total_pipeline']['p50_ms']}ms")

    return summary, per_q_results


def main():
    print("=" * 75)
    print("SCHOLARRAG PHASE 3D: RETRIEVAL ABLATION & PERFORMANCE OPTIMIZATION")
    print("=" * 75)

    dataset_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    questions = dataset["questions"]
    print(f"Loaded {len(questions)} frozen benchmark questions.")

    process = psutil.Process()
    mem_init_mb = process.memory_info().rss / (1024 * 1024)

    # 1. Initialize Shared Components
    print("\nInitializing retrieval pipeline components...")
    t_load_start = time.perf_counter()

    t0 = time.perf_counter()
    embedder = BGEEmbedder(query_instruction="") # Baseline uninstructed embedder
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
        device="cpu"
    )
    t_reranker_load = time.perf_counter() - t0

    total_load_duration = time.perf_counter() - t_load_start
    mem_after_load_mb = process.memory_info().rss / (1024 * 1024)

    print(f"Components loaded in {total_load_duration:.3f}s:")
    print(f"  - BGEEmbedder:        {t_embedder_load:.3f}s")
    print(f"  - QdrantVectorStore:  {t_vector_store_load:.3f}s")
    print(f"  - BM25Retriever:      {t_bm25_load:.3f}s")
    print(f"  - CrossEncoder:       {t_reranker_load:.3f}s")
    print(f"Memory footprint after load: {mem_after_load_mb:.2f} MB (Delta: +{mem_after_load_mb - mem_init_mb:.2f} MB)")

    # Warmup
    print("\nWarming up models...")
    _ = embedder.embed_query("warmup query")
    _ = embedder.embed_query(BGE_INSTRUCTION + "warmup query")
    _ = vector_store.search(embedder.embed_query("warmup"), top_k=5)
    _ = bm25_retriever.retrieve("warmup", top_k=5)
    _ = reranker.model.predict([("query", "passage text")])
    print("Warmup complete.")

    # EXPERIMENT MATRIX CONFIGURATIONS
    # Exp A: Retrieval Strategy Comparison (Dense vs BM25 vs Hybrid vs Hybrid + CE pool 20 -> 10)
    # Exp B: Cross-Encoder candidate pool (10 vs 20)
    # Exp C: Output Top-k (5 vs 10)
    # Exp D: BGE query instruction (disabled vs enabled)

    configs_to_run = [
        # --- Experiment A & C: Core Baselines with Top-5 and Top-10 (No query instruction) ---
        {
            "name": "dense_no_instr_k5",
            "strategy": "dense",
            "instruction": False,
            "pool": 0,
            "output_k": 5
        },
        {
            "name": "dense_no_instr_k10",
            "strategy": "dense",
            "instruction": False,
            "pool": 0,
            "output_k": 10
        },
        {
            "name": "bm25_k5",
            "strategy": "bm25",
            "instruction": False,
            "pool": 0,
            "output_k": 5
        },
        {
            "name": "bm25_k10",
            "strategy": "bm25",
            "instruction": False,
            "pool": 0,
            "output_k": 10
        },
        {
            "name": "hybrid_no_instr_k5",
            "strategy": "hybrid",
            "instruction": False,
            "pool": 20,
            "output_k": 5
        },
        {
            "name": "hybrid_no_instr_k10",
            "strategy": "hybrid",
            "instruction": False,
            "pool": 20,
            "output_k": 10
        },

        # --- Experiment B & C: Cross-Encoder Pool 10 vs Pool 20 (Top-5 and Top-10) ---
        {
            "name": "hybrid_ce_pool10_k5",
            "strategy": "hybrid_rerank",
            "instruction": False,
            "pool": 10,
            "output_k": 5
        },
        {
            "name": "hybrid_ce_pool10_k10",
            "strategy": "hybrid_rerank",
            "instruction": False,
            "pool": 10,
            "output_k": 10
        },
        {
            "name": "hybrid_ce_pool20_k5",
            "strategy": "hybrid_rerank",
            "instruction": False,
            "pool": 20,
            "output_k": 5
        },
        {
            "name": "hybrid_ce_pool20_k10",
            "strategy": "hybrid_rerank",
            "instruction": False,
            "pool": 20,
            "output_k": 10
        },

        # --- Experiment D: BGE Query Instruction Enabled (Dense, Hybrid, Hybrid+CE) ---
        {
            "name": "dense_with_instr_k5",
            "strategy": "dense",
            "instruction": True,
            "pool": 0,
            "output_k": 5
        },
        {
            "name": "dense_with_instr_k10",
            "strategy": "dense",
            "instruction": True,
            "pool": 0,
            "output_k": 10
        },
        {
            "name": "hybrid_with_instr_k5",
            "strategy": "hybrid",
            "instruction": True,
            "pool": 20,
            "output_k": 5
        },
        {
            "name": "hybrid_with_instr_k10",
            "strategy": "hybrid",
            "instruction": True,
            "pool": 20,
            "output_k": 10
        },
        {
            "name": "hybrid_ce_with_instr_pool20_k5",
            "strategy": "hybrid_rerank",
            "instruction": True,
            "pool": 20,
            "output_k": 5
        },
        {
            "name": "hybrid_ce_with_instr_pool20_k10",
            "strategy": "hybrid_rerank",
            "instruction": True,
            "pool": 20,
            "output_k": 10
        }
    ]

    all_summaries = {}
    all_per_question = {}

    for cfg in configs_to_run:
        summary, per_q = run_single_configuration(
            config_name=cfg["name"],
            questions=questions,
            embedder=embedder,
            vector_store=vector_store,
            bm25_retriever=bm25_retriever,
            reranker=reranker,
            strategy=cfg["strategy"],
            use_query_instruction=cfg["instruction"],
            ce_candidate_pool=cfg["pool"],
            output_k=cfg["output_k"]
        )
        all_summaries[cfg["name"]] = summary
        all_per_question[cfg["name"]] = per_q

    mem_end_mb = process.memory_info().rss / (1024 * 1024)

    env_metadata = {
        "os": f"{platform.system()}-{platform.release()}-{platform.version()}",
        "python_version": platform.python_version(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "peak_process_memory_mb": round(mem_end_mb, 2),
        "model_loading_latencies_s": {
            "embedder": round(t_embedder_load, 4),
            "vector_store": round(t_vector_store_load, 4),
            "bm25": round(t_bm25_load, 4),
            "cross_encoder": round(t_reranker_load, 4),
            "total_init": round(total_load_duration, 4)
        },
        "models": {
            "dense": "BAAI/bge-base-en-v1.5",
            "sparse": "BM25Okapi",
            "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2"
        },
        "benchmark": "scholarrag_eval_v1_frozen",
        "num_questions": len(questions)
    }

    final_results = {
        "phase": "3D",
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": env_metadata,
        "configurations": all_summaries
    }

    # Save output artifacts
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_file = results_dir / "phase_3d_ablation_results.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    per_q_file = results_dir / "phase_3d_per_question_results.json"
    with open(per_q_file, "w", encoding="utf-8") as f:
        json.dump(all_per_question, f, indent=2)

    print("\n" + "=" * 75)
    print("ALL ABLATIONS COMPLETED SUCCESSFULLY")
    print(f"Summary results written to: {summary_file}")
    print(f"Per-question results written to: {per_q_file}")
    print("=" * 75)


if __name__ == "__main__":
    main()

