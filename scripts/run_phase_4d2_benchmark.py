"""Execute ScholarRAG Phase 4D.2: Full 75-Question Generation Benchmark.

Runs end-to-end grounded generation across all 75 questions in the frozen benchmark:
- 30 Single-Hop (F001–F030)
- 20 Multi-Chunk (M001–M020)
- 25 Unanswerable (U001–U025)

Configuration:
- Hybrid RRF (k=60), dense pool 20, BM25 pool 20, top-10.
- Cross-encoder reranking: disabled.
- BGE query instruction: disabled.
- Model: qwen2.5:3b via Ollama, context_window=4096, max_context_tokens=3200.
- Sequential execution with per-question immediate JSONL persistence and resumption support.
- Transient error retry (1 retry per question).
"""
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import psutil

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.logger import setup_logger
from generation.citation_validator import CitationValidator
from generation.grounded_answer_generator import GroundedAnswerGenerator
from generation.ollama_provider import OllamaProvider

logger = setup_logger("phase_4d2_benchmark")


def is_degenerate(answer: str, abstained: bool) -> bool:
    """Checks if an answer is degenerate (e.g. empty or only citation tags without explanatory text)."""
    if abstained:
        return False
    clean = answer.strip()
    if not clean:
        return True
    # Strip citation tags and check remaining content length
    import re
    stripped = re.sub(r"\[\s*Doc(?:ument)?\s+\d+[^\]]*\]", "", clean).strip()
    if len(stripped) < 15:
        return True
    return False


def compute_group_metrics(records: List[Dict[str, Any]], group_name: str) -> Dict[str, Any]:
    """Computes comprehensive metrics for a subset of records."""
    total = len(records)
    if total == 0:
        return {"total": 0}

    successful = [r for r in records if r.get("error") is None]
    failed = [r for r in records if r.get("error") is not None]

    # Retrieval metrics (for answerable questions with gold chunks)
    has_gold = [r for r in successful if r.get("gold_chunk_ids")]
    if has_gold:
        recalls = [r["gold_recall"] for r in has_gold]
        complete_evidence_rate = sum(1 for r in has_gold if r["complete_evidence_set"]) / len(has_gold)
        in_context_rates = [r["gold_in_context_rate"] for r in has_gold]
        avg_recall = float(np.mean(recalls))
        avg_in_context = float(np.mean(in_context_rates))
    else:
        avg_recall = 1.0
        complete_evidence_rate = 1.0
        avg_in_context = 1.0

    # Generation metrics
    abstained_count = sum(1 for r in successful if r["abstained"])
    degenerate_count = sum(1 for r in successful if r["degenerate"])
    empty_count = sum(1 for r in successful if r["empty"])

    # Latencies
    gen_latencies = [r["latencies"]["generation_seconds"] for r in successful]
    total_latencies = [r["latencies"]["total_seconds"] for r in successful]

    if gen_latencies:
        mean_gen_lat = float(np.mean(gen_latencies))
        p50_gen_lat = float(np.percentile(gen_latencies, 50))
        p95_gen_lat = float(np.percentile(gen_latencies, 95))
    else:
        mean_gen_lat = p50_gen_lat = p95_gen_lat = 0.0

    if total_latencies:
        mean_tot_lat = float(np.mean(total_latencies))
        p95_tot_lat = float(np.percentile(total_latencies, 95))
    else:
        mean_tot_lat = p95_tot_lat = 0.0

    # Citation metrics (across non-abstained successful answers)
    non_abstained = [r for r in successful if not r["abstained"]]
    citation_bearing = [r for r in non_abstained if r["citation_summary"]["total_citations"] > 0]
    zero_citations = [r for r in non_abstained if r["citation_summary"]["total_citations"] == 0]
    has_invalid = [r for r in non_abstained if r["citation_summary"]["invalid_citations_count"] > 0]

    all_citations = sum(r["citation_summary"]["total_citations"] for r in non_abstained)
    all_valid_citations = sum(r["citation_summary"]["valid_citations_count"] for r in non_abstained)

    citation_bearing_rate = len(citation_bearing) / len(non_abstained) if non_abstained else 0.0
    citation_validity_rate = all_valid_citations / all_citations if all_citations > 0 else 0.0

    precisions = [
        r["citation_summary"]["citation_precision"]
        for r in non_abstained
        if r["citation_summary"]["total_citations"] > 0
    ]
    avg_precision = float(np.mean(precisions)) if precisions else 0.0

    return {
        "group_name": group_name,
        "total_questions": total,
        "successful_executions": len(successful),
        "failed_executions": len(failed),
        "execution_success_rate": round(len(successful) / total, 4),
        "retrieval_and_context": {
            "gold_recall_at_10": round(avg_recall, 4),
            "complete_evidence_set_at_10": round(complete_evidence_rate, 4),
            "gold_in_context_rate": round(avg_in_context, 4)
        },
        "generation_behavior": {
            "abstained_count": abstained_count,
            "abstention_rate": round(abstained_count / len(successful), 4) if successful else 0.0,
            "substantive_answers_count": len(successful) - abstained_count - degenerate_count,
            "degenerate_count": degenerate_count,
            "degenerate_rate": round(degenerate_count / len(successful), 4) if successful else 0.0,
            "empty_count": empty_count,
            "empty_rate": round(empty_count / len(successful), 4) if successful else 0.0,
        },
        "latency_seconds": {
            "mean_generation": round(mean_gen_lat, 2),
            "p50_generation": round(p50_gen_lat, 2),
            "p95_generation": round(p95_gen_lat, 2),
            "mean_total": round(mean_tot_lat, 2),
            "p95_total": round(p95_tot_lat, 2)
        },
        "citations": {
            "non_abstained_answers": len(non_abstained),
            "citation_bearing_count": len(citation_bearing),
            "citation_bearing_rate": round(citation_bearing_rate, 4),
            "zero_citation_count": len(zero_citations),
            "has_invalid_citations_count": len(has_invalid),
            "total_citations_emitted": all_citations,
            "valid_citations_count": all_valid_citations,
            "citation_validity_rate": round(citation_validity_rate, 4),
            "average_citation_precision": round(avg_precision, 4)
        }
    }


def run_benchmark():
    dataset_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    jsonl_output_path = results_dir / "phase_4d2_generation_results.jsonl"
    summary_output_path = results_dir / "phase_4d2_generation_summary.json"
    csv_output_path = results_dir / "phase_4d2_human_review.csv"

    logger.info(f"Loading frozen benchmark from {dataset_path}...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    questions = data.get("questions", data)

    # Check already completed question IDs for resumption
    completed_records: Dict[str, Dict[str, Any]] = {}
    if jsonl_output_path.exists():
        logger.info(f"Checking existing output file for resumption: {jsonl_output_path}")
        with open(jsonl_output_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rec = json.loads(line)
                        completed_records[rec["question_id"]] = rec
                    except Exception as e:
                        logger.warning(f"Failed to parse line in existing jsonl: {e}")
        logger.info(f"Found {len(completed_records)} already completed questions.")

    logger.info("Initializing GroundedAnswerGenerator for Phase 4D.2...")
    llm = OllamaProvider(timeout_seconds=300)
    validator = CitationValidator()
    generator = GroundedAnswerGenerator(
        llm=llm,
        validator=validator,
        top_k=10,
        max_context_tokens=3200,
        enable_reranker=False
    )

    total_start_time = time.perf_counter()
    mem_initial = psutil.virtual_memory()
    logger.info(f"Initial Memory: Total={mem_initial.total / (1024**3):.2f}GB, Avail={mem_initial.available / (1024**3):.2f}GB")

    print(f"\n================ STARTING PHASE 4D.2 FULL BENCHMARK (75 QUESTIONS) ================\n")

    for idx, qdata in enumerate(questions, 1):
        qid = qdata["question_id"]
        qtype = qdata["question_type"]
        question_text = qdata["question"]
        gold_chunks = qdata.get("relevant_chunk_ids", [])
        expected_ans = qdata.get("expected_answer")
        topic = qdata.get("topic")

        if qid in completed_records:
            print(f"[{idx}/75] Skipping QID: {qid} (already completed)")
            continue

        print(f"[{idx}/75] Running QID: {qid} ({qtype}) | Topic: {topic}")
        print(f"      Question: {question_text[:75]}...")

        # Execution with 1 transient retry
        retry_attempted = False
        retry_succeeded = False
        original_error: Optional[str] = None
        record = None
        elapsed = 0.0

        for attempt in (1, 2):
            start_time = time.perf_counter()
            try:
                record = generator.answer_question(
                    question=question_text,
                    top_k=10,
                    rerank=False
                )
                elapsed = time.perf_counter() - start_time
                if attempt == 2:
                    retry_succeeded = True
                break
            except Exception as e:
                elapsed = time.perf_counter() - start_time
                if attempt == 1:
                    logger.warning(f"Question {qid} encountered transient error on attempt 1: {e}. Retrying once...")
                    retry_attempted = True
                    original_error = str(e)
                    time.sleep(3.0)
                else:
                    logger.error(f"Question {qid} failed after retry: {e}", exc_info=True)
                    original_error = f"Attempt 1: {original_error} | Attempt 2: {e}"

        if record is not None:
            retrieved_chunk_ids = [c.chunk_id for c in record.retrieved_chunks]
            included_chunk_ids = record.context_budget.included_chunk_ids
            omitted_chunk_ids = record.context_budget.omitted_chunk_ids

            gold_retrieved = [gid for gid in gold_chunks if gid in retrieved_chunk_ids]
            gold_in_context = [gid for gid in gold_chunks if gid in included_chunk_ids]
            gold_omitted = [gid for gid in gold_chunks if gid in omitted_chunk_ids]

            gold_recall = len(gold_retrieved) / len(gold_chunks) if gold_chunks else 1.0
            complete_evidence_set = len(gold_retrieved) == len(gold_chunks)
            gold_in_context_rate = len(gold_in_context) / len(gold_chunks) if gold_chunks else 1.0
            all_gold_in_context = len(gold_in_context) == len(gold_chunks)

            deg = is_degenerate(record.answer, record.abstained)
            emp = len(record.answer.strip()) == 0

            result_item = {
                "question_id": qid,
                "question_type": qtype,
                "topic": topic,
                "question": question_text,
                "expected_answer": expected_ans,
                "gold_chunk_ids": gold_chunks,
                "retrieved_chunk_ids": retrieved_chunk_ids,
                "gold_chunks_retrieved": gold_retrieved,
                "gold_chunks_in_context": gold_in_context,
                "gold_chunks_omitted": gold_omitted,
                "gold_recall": gold_recall,
                "complete_evidence_set": complete_evidence_set,
                "gold_in_context_rate": gold_in_context_rate,
                "all_gold_in_context": all_gold_in_context,
                "generated_answer": record.answer,
                "raw_response": record.raw_response,
                "abstained": record.abstained,
                "refusal_reason": record.refusal_reason,
                "substantive": not record.abstained and not deg and not emp,
                "degenerate": deg,
                "empty": emp,
                "context_budget": record.context_budget.model_dump(),
                "citation_summary": record.citation_summary.model_dump(),
                "latencies": {
                    "retrieval_seconds": record.retrieval_latency,
                    "generation_seconds": record.generation_latency,
                    "total_seconds": record.total_latency,
                    "measured_wall_seconds": round(elapsed, 4)
                },
                "model_config": {
                    "model": generator.llm.model,
                    "context_window": generator.llm.context_window,
                    "max_context_tokens": generator.max_context_tokens,
                    "top_k": 10,
                    "reranker": "disabled"
                },
                "retry_info": {
                    "retry_attempted": retry_attempted,
                    "retry_succeeded": retry_succeeded,
                    "original_error": original_error
                },
                "error": None
            }

            print(f"      Done in {elapsed:.2f}s | Abstained: {record.abstained} | "
                  f"Citations: {record.citation_summary.total_citations} (Valid: {record.citation_summary.valid_citations_count})")
            if record.abstained:
                print(f"      Answer: [ABSTAINED: {record.answer}]")
            elif deg:
                print(f"      Answer: [DEGENERATE: {record.answer[:70]}...]")
            else:
                print(f"      Answer: {record.answer[:80]}...")

        else:
            # Failed record
            result_item = {
                "question_id": qid,
                "question_type": qtype,
                "topic": topic,
                "question": question_text,
                "expected_answer": expected_ans,
                "gold_chunk_ids": gold_chunks,
                "retrieved_chunk_ids": [],
                "gold_chunks_retrieved": [],
                "gold_chunks_in_context": [],
                "gold_chunks_omitted": [],
                "gold_recall": 0.0,
                "complete_evidence_set": False,
                "gold_in_context_rate": 0.0,
                "all_gold_in_context": False,
                "generated_answer": "",
                "raw_response": "",
                "abstained": False,
                "refusal_reason": None,
                "substantive": False,
                "degenerate": False,
                "empty": True,
                "context_budget": {},
                "citation_summary": {
                    "total_citations": 0,
                    "valid_citations_count": 0,
                    "invalid_citations_count": 0,
                    "citation_validity_rate": 0.0,
                    "citation_precision": 0.0,
                    "citations": []
                },
                "latencies": {
                    "retrieval_seconds": 0.0,
                    "generation_seconds": 0.0,
                    "total_seconds": round(elapsed, 4),
                    "measured_wall_seconds": round(elapsed, 4)
                },
                "model_config": {
                    "model": generator.llm.model,
                    "context_window": generator.llm.context_window,
                    "max_context_tokens": generator.max_context_tokens,
                    "top_k": 10,
                    "reranker": "disabled"
                },
                "retry_info": {
                    "retry_attempted": retry_attempted,
                    "retry_succeeded": retry_succeeded,
                    "original_error": original_error
                },
                "error": original_error or "Execution failed"
            }
            print(f"      FAILED: {original_error}")

        # Persist immediately to JSONL
        with open(jsonl_output_path, "a", encoding="utf-8") as f_out:
            f_out.write(json.dumps(result_item, ensure_ascii=False) + "\n")
            f_out.flush()
            os.fsync(f_out.fileno())

        completed_records[qid] = result_item

    # Benchmark execution complete; re-read all 75 records in canonical dataset order
    canonical_records = []
    for q in questions:
        qid = q["question_id"]
        if qid in completed_records:
            canonical_records.append(completed_records[qid])
        else:
            logger.error(f"Missing record for question ID: {qid}")

    total_benchmark_time = time.perf_counter() - total_start_time
    mem_final = psutil.virtual_memory()

    # Split into categories
    single_hop = [r for r in canonical_records if r["question_type"] == "single_hop"]
    multi_chunk = [r for r in canonical_records if r["question_type"] == "multi_chunk"]
    unanswerable = [r for r in canonical_records if r["question_type"] == "unanswerable"]
    answerable = single_hop + multi_chunk

    summary = {
        "benchmark_name": "ScholarRAG Phase 4D.2 Full 75-Question Generation Benchmark",
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_benchmark_time_seconds": round(total_benchmark_time, 2),
        "total_benchmark_time_hours": round(total_benchmark_time / 3600, 2),
        "configuration": {
            "retriever": "Hybrid RRF (Dense BGE-base-en-v1.5 + Sparse BM25, k=60)",
            "dense_pool_size": 20,
            "sparse_pool_size": 20,
            "final_top_k": 10,
            "reranker": "disabled",
            "bge_query_instruction": "disabled",
            "model": "qwen2.5:3b",
            "context_window": 4096,
            "context_budget": 3200,
            "temperature": 0.1,
            "max_tokens": 512
        },
        "system_resources": {
            "ram_total_gb": round(mem_final.total / (1024**3), 2),
            "ram_available_gb": round(mem_final.available / (1024**3), 2),
            "ram_used_gb": round((mem_final.total - mem_final.available) / (1024**3), 2),
        },
        "aggregate_all_75": compute_group_metrics(canonical_records, "all_75"),
        "aggregate_answerable_50": compute_group_metrics(answerable, "answerable_50"),
        "aggregate_single_hop_30": compute_group_metrics(single_hop, "single_hop_30"),
        "aggregate_multi_chunk_20": compute_group_metrics(multi_chunk, "multi_chunk_20"),
        "aggregate_unanswerable_25": compute_group_metrics(unanswerable, "unanswerable_25"),
    }

    # Ensure JSONL has all records in strict canonical order at the end
    with open(jsonl_output_path, "w", encoding="utf-8") as f_out:
        for r in canonical_records:
            f_out.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Save summary JSON
    with open(summary_output_path, "w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, indent=2, ensure_ascii=False)

    # Save Human Review CSV
    csv_headers = [
        "question_id",
        "category",
        "question",
        "generated_answer",
        "expected_answer",
        "abstained",
        "answer_correct",
        "answer_complete",
        "evidence_supported",
        "citation_quality",
        "abstention_appropriate",
        "degenerate_output",
        "reviewer_notes",
        "review_status"
    ]
    with open(csv_output_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_headers)
        writer.writeheader()
        for r in canonical_records:
            writer.writerow({
                "question_id": r["question_id"],
                "category": r["question_type"],
                "question": r["question"],
                "generated_answer": r["generated_answer"],
                "expected_answer": r.get("expected_answer") or "",
                "abstained": r["abstained"],
                "answer_correct": "pending",
                "answer_complete": "pending",
                "evidence_supported": "pending",
                "citation_quality": "pending",
                "abstention_appropriate": "pending",
                "degenerate_output": r["degenerate"],
                "reviewer_notes": "",
                "review_status": "pending"
            })

    print(f"\n================ BENCHMARK EXECUTION COMPLETE ================")
    print(f"Total Questions Evaluated: {len(canonical_records)}/75")
    print(f"Results JSONL: {jsonl_output_path}")
    print(f"Summary JSON:  {summary_output_path}")
    print(f"Review CSV:    {csv_output_path}\n")


if __name__ == "__main__":
    run_benchmark()
