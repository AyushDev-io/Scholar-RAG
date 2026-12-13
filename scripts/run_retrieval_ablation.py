"""Controlled Retrieval Ablation & Performance Optimization Runner.
Executes Experiments A, B, C, D across the 75 frozen benchmark questions in scholarrag_eval_v1.
Balances retrieval quality, complete evidence coverage, latency, and memory consumption.
"""
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import psutil
from evaluation.retrieval_metrics import (
    aggregate_group_metrics,
    calc_stats,
    compute_metrics_for_question,
    initialize_eval_components,
    run_hybrid_pool,
)
from retrieval.bm25_retriever import BM25Retriever
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.dense_retriever import RetrievedChunk
from retrieval.embedder import BGEEmbedder
from retrieval.vector_store import QdrantVectorStore

BGE_INSTRUCTION = "Represent this sentence for searching relevant passages: "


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


def _execute_strategy(
    strategy: str,
    effective_query: str,
    q_text: str,
    embedder: BGEEmbedder,
    vector_store: QdrantVectorStore,
    bm25_retriever: BM25Retriever,
    reranker: CrossEncoderReranker,
    ce_candidate_pool: int,
    output_k: int,
) -> Tuple[List[RetrievedChunk], List[float], Dict[str, float]]:
    """Executes one retrieval strategy and returns chunks, top scores, and stage timings."""
    timings = {"embed": 0.0, "dense_search": 0.0, "bm25": 0.0, "fusion": 0.0, "rerank": 0.0}

    if strategy == "dense":
        t0 = time.perf_counter()
        query_vector = embedder.embed_query(effective_query)
        timings["embed"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        raw_results = vector_store.search(
            query_vector=query_vector,
            top_k=output_k,
            score_threshold=None,
            exclude_sections=["References"],
        )
        timings["dense_search"] = time.perf_counter() - t1
        chunks = [RetrievedChunk.from_search_result(r) for r in raw_results]
        return chunks, [c.similarity_score for c in chunks], timings

    if strategy == "bm25":
        t0 = time.perf_counter()
        chunks = bm25_retriever.retrieve(q_text, top_k=output_k)
        timings["bm25"] = time.perf_counter() - t0
        return chunks, [getattr(c, "bm25_score", 0.0) for c in chunks], timings

    if strategy == "hybrid":
        chunks, _, _, pool_timings = run_hybrid_pool(
            effective_query, q_text, embedder, vector_store, bm25_retriever,
            pool_size=20, top_k=output_k,
        )
        timings.update(pool_timings)
        return chunks, [getattr(c, "rrf_score", 0.0) for c in chunks], timings

    if strategy == "hybrid_rerank":
        fusion_candidates, _, _, pool_timings = run_hybrid_pool(
            effective_query, q_text, embedder, vector_store, bm25_retriever,
            pool_size=ce_candidate_pool, top_k=ce_candidate_pool,
        )
        timings.update(pool_timings)
        t4 = time.perf_counter()
        chunks = reranker.rerank(q_text, fusion_candidates, top_k=output_k)
        timings["rerank"] = time.perf_counter() - t4
        return chunks, [getattr(c, "cross_encoder_score", 0.0) for c in chunks], timings

    raise ValueError(f"Unknown strategy: {strategy}")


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

    t_embed_list, t_dense_search_list, t_bm25_list = [], [], []
    t_fusion_list, t_rerank_list, t_total_list = [], [], []
    per_q_results = []

    for q_item in questions:
        qid = q_item["question_id"]
        q_type = q_item["question_type"]
        q_text = q_item["question"]
        gold_chunks = q_item.get("relevant_chunk_ids", [])
        effective_query = (BGE_INSTRUCTION + q_text) if use_query_instruction else q_text

        t_start_total = time.perf_counter()
        retrieved_chunks, top_scores, timings = _execute_strategy(
            strategy=strategy,
            effective_query=effective_query,
            q_text=q_text,
            embedder=embedder,
            vector_store=vector_store,
            bm25_retriever=bm25_retriever,
            reranker=reranker,
            ce_candidate_pool=ce_candidate_pool,
            output_k=output_k,
        )
        t_total = time.perf_counter() - t_start_total

        t_embed_list.append(timings["embed"])
        t_dense_search_list.append(timings["dense_search"])
        t_bm25_list.append(timings["bm25"])
        t_fusion_list.append(timings["fusion"])
        t_rerank_list.append(timings["rerank"])
        t_total_list.append(t_total)

        retrieved_ids = [c.chunk_id for c in retrieved_chunks]
        metric_data = compute_metrics_for_question(gold_chunks, retrieved_ids, ks=[1, 3, 5, 10])

        per_q_results.append({
            "config_name": config_name,
            "question_id": qid,
            "question_type": q_type,
            "question": q_text,
            "gold_chunk_ids": gold_chunks,
            "retrieved_chunk_ids": retrieved_ids,
            "top_scores": [round(float(s), 4) for s in top_scores],
            "latencies_s": {
                "t_embed": round(timings["embed"], 4),
                "t_dense_search": round(timings["dense_search"], 4),
                "t_bm25": round(timings["bm25"], 4),
                "t_fusion": round(timings["fusion"], 4),
                "t_rerank": round(timings["rerank"], 4),
                "t_total": round(t_total, 4),
            },
            "relevance_ranks": metric_data["relevance_ranks"],
            "metrics": metric_data["metrics"],
        })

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
    print("SCHOLARRAG: RETRIEVAL ABLATION & PERFORMANCE OPTIMIZATION")
    print("=" * 75)

    dataset_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    questions = dataset["questions"]
    print(f"Loaded {len(questions)} frozen benchmark questions.")

    process = psutil.Process()
    mem_init_mb = process.memory_info().rss / (1024 * 1024)

    # 1. Initialize and warm up shared components
    print("\nInitializing and warming up retrieval pipeline components...")
    embedder, vector_store, bm25_retriever, reranker, load_times = initialize_eval_components(
        query_instruction_warmup=BGE_INSTRUCTION
    )
    mem_after_load_mb = process.memory_info().rss / (1024 * 1024)

    print(f"Components loaded in {load_times['total_init']:.3f}s:")
    print(f"  - BGEEmbedder:        {load_times['embedder']:.3f}s")
    print(f"  - QdrantVectorStore:  {load_times['vector_store']:.3f}s")
    print(f"  - BM25Retriever:      {load_times['bm25']:.3f}s")
    print(f"  - CrossEncoder:       {load_times['cross_encoder']:.3f}s")
    print(f"Memory footprint after load: {mem_after_load_mb:.2f} MB (Delta: +{mem_after_load_mb - mem_init_mb:.2f} MB)")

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
        "model_loading_latencies_s": load_times,
        "models": {
            "dense": "BAAI/bge-base-en-v1.5",
            "sparse": "BM25Okapi",
            "cross_encoder": "cross-encoder/ms-marco-MiniLM-L-6-v2"
        },
        "benchmark": "scholarrag_eval_v1_frozen",
        "num_questions": len(questions)
    }

    final_results = {
        "experiment": "retrieval_ablation",
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "environment": env_metadata,
        "configurations": all_summaries
    }

    # Save output artifacts
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_file = results_dir / "retrieval_ablation_results.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)

    per_q_file = results_dir / "retrieval_ablation_per_question_results.json"
    with open(per_q_file, "w", encoding="utf-8") as f:
        json.dump(all_per_question, f, indent=2)

    print("\n" + "=" * 75)
    print("ALL ABLATIONS COMPLETED SUCCESSFULLY")
    print(f"Summary results written to: {summary_file}")
    print(f"Per-question results written to: {per_q_file}")
    print("=" * 75)


if __name__ == "__main__":
    main()

