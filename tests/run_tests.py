"""End-to-end RAG test runner over all 75 benchmark questions in tests/questions.json.

Runs every question through GroundedAnswerGenerator (Hybrid RRF + Qwen 2.5 3B via Ollama)
and writes all results into tests/results_baseline.json (overwriting if it exists).
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generation.grounded_answer_generator import GroundedAnswerGenerator
from generation.ollama_provider import OllamaProvider
from scripts.query import reconcile_citations

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
RESULTS_PATH = Path(__file__).resolve().parent / "results_baseline.json"


def evaluate_answer(
    item: Dict[str, Any],
    answer: str,
    abstained: bool,
    sources_used: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Evaluates an app response by abstention (unanswerable) or keywords/source (answerable)."""
    expected_answerability = item["expected_answerability"]
    expected_sources = item.get("expected_sources", [])
    expected_keywords = item.get("expected_keywords", [])
    min_kw = item.get("check", {}).get("min_keyword_matches", 1)

    if expected_answerability == "unanswerable":
        passed = bool(abstained)
        return {
            "passed": passed,
            "mode": "abstain",
            "abstained": abstained,
            "reason": "Correctly abstained" if passed else "Failed to abstain on unanswerable question",
        }

    if abstained or not answer or not answer.strip():
        return {
            "passed": False,
            "mode": "answerable_keywords_or_source",
            "abstained": abstained,
            "keyword_match": False,
            "matched_keywords": [],
            "source_match": False,
            "matched_sources": [],
            "reason": "False abstention or empty answer on answerable question",
        }

    answer_lower = answer.lower()
    matched_keywords = [kw for kw in expected_keywords if kw.lower() in answer_lower]
    keyword_match = len(matched_keywords) >= min(min_kw, max(1, len(expected_keywords)))

    cited_arxiv_ids = {s["arxiv_id"] for s in sources_used if s.get("cited") and s.get("arxiv_id")}
    retrieved_arxiv_ids = {s["arxiv_id"] for s in sources_used if s.get("arxiv_id")}
    used_arxiv_ids = cited_arxiv_ids if cited_arxiv_ids else retrieved_arxiv_ids
    matched_sources = [src for src in expected_sources if src in used_arxiv_ids]
    source_match = len(matched_sources) > 0

    passed = bool(keyword_match or source_match)
    if passed:
        reasons = []
        if source_match:
            reasons.append(f"source_match={matched_sources}")
        if keyword_match:
            reasons.append(f"keyword_match={matched_keywords}")
        reason = "Passed (" + ", ".join(reasons) + ")"
    else:
        reason = "Answer did not match expected keywords or expected source documents"

    return {
        "passed": passed,
        "mode": "answerable_keywords_or_source",
        "abstained": abstained,
        "keyword_match": keyword_match,
        "matched_keywords": matched_keywords,
        "source_match": source_match,
        "matched_sources": matched_sources,
        "reason": reason,
    }


def write_results(
    results: List[Dict[str, Any]],
    total_questions: int,
    start_wall: float,
    completed: bool,
) -> None:
    """Writes all results to tests/results_baseline.json, overwriting any existing file."""
    passed_count = sum(1 for r in results if r["pass_fail"] == "pass")
    failed_count = sum(1 for r in results if r["pass_fail"] == "fail")
    error_count = sum(1 for r in results if r.get("error") is not None)

    payload = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "completed": completed,
        "total_questions": total_questions,
        "executed": len(results),
        "passed": passed_count,
        "failed": failed_count,
        "errors": error_count,
        "duration_seconds": round(time.perf_counter() - start_wall, 2),
        "results": results,
    }
    RESULTS_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    data = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions: List[Dict[str, Any]] = data["questions"]
    total = len(questions)

    print(f"Loaded {total} questions from {QUESTIONS_PATH}", flush=True)
    print("Initializing GroundedAnswerGenerator (Hybrid RRF + Qwen 2.5 3B)...", flush=True)

    start_wall = time.perf_counter()
    llm = OllamaProvider(timeout_seconds=300)
    generator = GroundedAnswerGenerator(
        llm=llm,
        top_k=10,
        max_context_tokens=3200,
        enable_reranker=False,
    )

    results: List[Dict[str, Any]] = []
    # Overwrite any stale baseline results file at run start
    write_results(results, total, start_wall, completed=False)

    for idx, item in enumerate(questions, 1):
        qid = item["id"]
        qtext = item["question"]
        q_start = time.perf_counter()

        try:
            record = generator.answer_question(question=qtext, top_k=10, rerank=False)
            reconciled = reconcile_citations(
                citations=record.citation_summary.citations,
                context_chunks=record.retrieved_chunks,
            )
            cited_chunk_ids = {
                rc.actual_chunk_id or rc.emitted_chunk_id
                for rc in reconciled
                if (rc.actual_chunk_id or rc.emitted_chunk_id)
            }

            sources_used: List[Dict[str, Any]] = []
            for chunk in record.retrieved_chunks:
                sources_used.append({
                    "chunk_id": chunk.chunk_id,
                    "arxiv_id": chunk.arxiv_id,
                    "title": chunk.title,
                    "section": chunk.section,
                    "cited": chunk.chunk_id in cited_chunk_ids,
                    "score": chunk.similarity_score,
                })

            check = evaluate_answer(
                item=item,
                answer=record.answer,
                abstained=record.abstained,
                sources_used=sources_used,
            )
            pass_fail = "pass" if check["passed"] else "fail"
            entry: Dict[str, Any] = {
                "id": qid,
                "question_type": item.get("question_type"),
                "question": qtext,
                "expected_answerability": item.get("expected_answerability"),
                "answer": record.answer,
                "abstained": record.abstained,
                "sources_used": sources_used,
                "pass_fail": pass_fail,
                "check_details": check,
                "latency_seconds": record.total_latency,
                "error": None,
            }
        except Exception as exc:
            elapsed = round(time.perf_counter() - q_start, 4)
            err_msg = f"{type(exc).__name__}: {exc}"
            entry = {
                "id": qid,
                "question_type": item.get("question_type"),
                "question": qtext,
                "expected_answerability": item.get("expected_answerability"),
                "answer": None,
                "abstained": None,
                "sources_used": [],
                "pass_fail": "fail",
                "check_details": {"passed": False, "reason": f"Execution error: {err_msg}"},
                "latency_seconds": elapsed,
                "error": err_msg,
            }

        results.append(entry)
        write_results(results, total, start_wall, completed=(idx == total))

        passed_so_far = sum(1 for r in results if r["pass_fail"] == "pass")
        failed_so_far = len(results) - passed_so_far
        status_label = entry["pass_fail"].upper()
        err_suffix = f" | ERROR: {entry['error']}" if entry["error"] else ""
        print(
            f"[{idx}/{total}] {qid}: {status_label} ({entry['latency_seconds']:.1f}s) "
            f"| Running: {passed_so_far} passed, {failed_so_far} failed{err_suffix}",
            flush=True,
        )

    passed_total = sum(1 for r in results if r["pass_fail"] == "pass")
    failed_total = len(results) - passed_total
    error_total = sum(1 for r in results if r.get("error") is not None)
    total_time = time.perf_counter() - start_wall

    print("-" * 60, flush=True)
    print(
        f"FINAL RESULTS: {passed_total}/{total} PASSED, {failed_total}/{total} FAILED "
        f"(errors: {error_total}) in {total_time:.1f}s",
        flush=True,
    )
    print(f"Saved results to {RESULTS_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
