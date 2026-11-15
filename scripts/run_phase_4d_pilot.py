"""Execute ScholarRAG Phase 4D Controlled Generation Pilot on 9 questions."""
import json
import os
import sys
import time
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import get_settings
from configs.logger import setup_logger
from generation.grounded_answer_generator import GroundedAnswerGenerator
from retrieval.hybrid_retriever import HybridRetriever, get_hybrid_retriever

logger = setup_logger("phase_4d_pilot")

PILOT_QUESTION_IDS = [
    # 3 Factual single-hop
    "F001", "F002", "F011",
    # 3 Multi-chunk synthesis
    "M001", "M002", "M006",
    # 3 Unanswerable
    "U001", "U005", "U021"
]


def run_pilot():
    dataset_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    jsonl_output_path = results_dir / "phase_4d_pilot_results.jsonl"
    summary_output_path = results_dir / "phase_4d_pilot_summary.json"

    logger.info(f"Loading frozen benchmark from {dataset_path}...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    questions = data.get("questions", data)
    qmap = {q["question_id"]: q for q in questions}

    logger.info("Initializing GroundedAnswerGenerator (Hybrid RRF top-10, Qwen 2.5 3B)...")
    generator = GroundedAnswerGenerator(
        top_k=10,
        max_context_tokens=3200,
        enable_reranker=False
    )

    records = []
    # Clear / create clean output JSONL file
    if jsonl_output_path.exists():
        jsonl_output_path.unlink()

    print(f"\n================ STARTING PHASE 4D PILOT (9 QUESTIONS) ================\n")

    for idx, qid in enumerate(PILOT_QUESTION_IDS, 1):
        qdata = qmap[qid]
        qtype = qdata["question_type"]
        question_text = qdata["question"]
        gold_chunks = qdata.get("relevant_chunk_ids", [])
        expected_ans = qdata.get("expected_answer")

        print(f"[{idx}/9] Running QID: {qid} ({qtype})")
        print(f"      Question: {question_text[:75]}...")

        start_time = time.perf_counter()
        try:
            record = generator.answer_question(
                question=question_text,
                top_k=10,
                rerank=False
            )
            elapsed = time.perf_counter() - start_time

            # Compute gold evidence retrieval & context metrics
            retrieved_chunk_ids = [c.chunk_id for c in record.retrieved_chunks]
            included_chunk_ids = record.context_budget.included_chunk_ids
            omitted_chunk_ids = record.context_budget.omitted_chunk_ids

            gold_retrieved = [gid for gid in gold_chunks if gid in retrieved_chunk_ids]
            gold_in_context = [gid for gid in gold_chunks if gid in included_chunk_ids]
            gold_omitted = [gid for gid in gold_chunks if gid in omitted_chunk_ids]

            gold_recall = len(gold_retrieved) / len(gold_chunks) if gold_chunks else 1.0
            gold_in_context_rate = len(gold_in_context) / len(gold_chunks) if gold_chunks else 1.0

            # Structure full per-question result
            result_item = {
                "question_id": qid,
                "question_type": qtype,
                "topic": qdata.get("topic"),
                "question": question_text,
                "expected_answer": expected_ans,
                "gold_chunk_ids": gold_chunks,
                "retrieved_chunk_ids": retrieved_chunk_ids,
                "gold_chunks_retrieved": gold_retrieved,
                "gold_chunks_in_context": gold_in_context,
                "gold_chunks_omitted": gold_omitted,
                "gold_recall": gold_recall,
                "gold_in_context_rate": gold_in_context_rate,
                "generated_answer": record.answer,
                "raw_response": record.raw_response,
                "abstained": record.abstained,
                "refusal_reason": record.refusal_reason,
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
                "error": None
            }

            print(f"      Done in {elapsed:.2f}s | Abstained: {record.abstained} | "
                  f"Citations: {record.citation_summary.total_citations} (Valid: {record.citation_summary.valid_citations_count})")
            if record.abstained:
                print(f"      Answer: [ABSTAINED: {record.answer}]")
            else:
                print(f"      Answer: {record.answer[:90]}...")

        except Exception as e:
            elapsed = time.perf_counter() - start_time
            logger.error(f"Error processing question {qid}: {e}", exc_info=True)
            result_item = {
                "question_id": qid,
                "question_type": qtype,
                "question": question_text,
                "gold_chunk_ids": gold_chunks,
                "error": str(e),
                "abstained": False,
                "latencies": {"total_seconds": round(elapsed, 4)}
            }
            print(f"      FAILED with error: {e}")

        records.append(result_item)

        # Flush to JSONL immediately
        with open(jsonl_output_path, "a", encoding="utf-8") as f_out:
            f_out.write(json.dumps(result_item, ensure_ascii=False) + "\n")
            f_out.flush()

    # Calculate aggregate summary
    total_q = len(records)
    successful_q = [r for r in records if r.get("error") is None]
    single_hop = [r for r in successful_q if r["question_type"] == "single_hop"]
    multi_chunk = [r for r in successful_q if r["question_type"] == "multi_chunk"]
    unanswerable = [r for r in successful_q if r["question_type"] == "unanswerable"]

    correct_abstentions = sum(1 for r in unanswerable if r["abstained"])
    false_abstentions = sum(1 for r in single_hop + multi_chunk if r["abstained"])
    false_answers = sum(1 for r in unanswerable if not r["abstained"])

    total_citations = sum(r["citation_summary"]["total_citations"] for r in successful_q)
    valid_citations = sum(r["citation_summary"]["valid_citations_count"] for r in successful_q)
    l2_relevant_citations = sum(
        1 for r in successful_q
        for c in r["citation_summary"]["citations"]
        if c.get("level2_lexically_relevant")
    )

    avg_retrieval_lat = sum(r["latencies"]["retrieval_seconds"] for r in successful_q) / len(successful_q)
    avg_gen_lat = sum(r["latencies"]["generation_seconds"] for r in successful_q) / len(successful_q)
    avg_total_lat = sum(r["latencies"]["total_seconds"] for r in successful_q) / len(successful_q)

    summary = {
        "pilot_name": "Phase 4D Controlled Generation Pilot",
        "total_questions": total_q,
        "successful_runs": len(successful_q),
        "failed_runs": total_q - len(successful_q),
        "configuration": {
            "retriever": "Hybrid RRF (Dense BGE + Sparse BM25, k=60)",
            "top_k": 10,
            "reranker": "disabled",
            "model": "qwen2.5:3b",
            "context_window": 4096,
            "context_budget": 3200
        },
        "retrieval_context_continuity": {
            "single_hop_gold_recall": sum(r["gold_recall"] for r in single_hop) / len(single_hop) if single_hop else 0.0,
            "single_hop_gold_in_context_rate": sum(r["gold_in_context_rate"] for r in single_hop) / len(single_hop) if single_hop else 0.0,
            "multi_chunk_gold_recall": sum(r["gold_recall"] for r in multi_chunk) / len(multi_chunk) if multi_chunk else 0.0,
            "multi_chunk_gold_in_context_rate": sum(r["gold_in_context_rate"] for r in multi_chunk) / len(multi_chunk) if multi_chunk else 0.0,
        },
        "generation_and_abstention": {
            "unanswerable_total": len(unanswerable),
            "correct_abstentions": correct_abstentions,
            "false_answers_on_unanswerable": false_answers,
            "answerable_total": len(single_hop) + len(multi_chunk),
            "false_abstentions_on_answerable": false_abstentions,
            "substantive_answers_generated": len(single_hop) + len(multi_chunk) - false_abstentions
        },
        "citation_validation": {
            "total_citations_detected": total_citations,
            "valid_citations_count_level1": valid_citations,
            "level1_citation_validity_rate": round(valid_citations / total_citations, 4) if total_citations > 0 else 0.0,
            "level2_lexically_relevant_count": l2_relevant_citations,
            "level2_lexical_relevance_rate": round(l2_relevant_citations / total_citations, 4) if total_citations > 0 else 0.0,
            "level3_status": "not_evaluated"
        },
        "runtime_performance": {
            "average_retrieval_latency_seconds": round(avg_retrieval_lat, 4),
            "average_generation_latency_seconds": round(avg_gen_lat, 4),
            "average_total_latency_seconds": round(avg_total_lat, 4)
        }
    }

    with open(summary_output_path, "w", encoding="utf-8") as f_sum:
        json.dump(summary, f_sum, indent=2, ensure_ascii=False)

    print(f"\n================ PILOT COMPLETE ================")
    print(f"Results saved to: {jsonl_output_path}")
    print(f"Summary saved to: {summary_output_path}\n")


if __name__ == "__main__":
    run_pilot()

