"""Evaluation script for generating baseline QA reports over sample questions."""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Optional

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logger import setup_logger
from generation.answer_generator import BaselineAnswerGenerator

logger = setup_logger("baseline_report")

DEFAULT_EVAL_QUESTIONS = [
    "What are the main approaches to training large language models?",
    "How does retrieval augmented generation mitigate hallucinations in language models?",
    "What methods are commonly used for contrastive representation learning in NLP?",
]


def run_baseline_evaluation(
    questions: Optional[List[str]] = None,
    top_k: int = 5,
    output_report_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Runs a batch of evaluation queries and calculates baseline latency & retrieval metrics."""
    eval_questions = questions or DEFAULT_EVAL_QUESTIONS
    generator = BaselineAnswerGenerator(top_k=top_k)

    results = []
    total_ret_latency = 0.0
    total_gen_latency = 0.0
    total_latency = 0.0

    print("=" * 70)
    print("RUNNING SCHOLARRAG BASELINE EVALUATION")
    print(f"Number of test questions: {len(eval_questions)}, Top-k: {top_k}")
    print("=" * 70)

    for i, q in enumerate(eval_questions, 1):
        print(f"\n[{i}/{len(eval_questions)}] Querying: '{q}'")
        res = generator.answer_question(q, top_k=top_k)

        total_ret_latency += res.retrieval_latency
        total_gen_latency += res.generation_latency
        total_latency += res.total_latency

        item_result = {
            "question": res.question,
            "answer": res.answer,
            "retrieval_latency": res.retrieval_latency,
            "generation_latency": res.generation_latency,
            "total_latency": res.total_latency,
            "retrieved_count": len(res.retrieved_chunks),
            "citations_count": len(res.citations),
            "top_similarity_score": res.retrieved_chunks[0].similarity_score if res.retrieved_chunks else 0.0,
            "citations": res.citations
        }
        results.append(item_result)
        print(f"  -> Total latency: {res.total_latency:.2f}s (Top score: {item_result['top_similarity_score']:.4f})")

    n = max(1, len(eval_questions))
    report = {
        "num_questions": len(eval_questions),
        "top_k": top_k,
        "avg_retrieval_latency_s": round(total_ret_latency / n, 4),
        "avg_generation_latency_s": round(total_gen_latency / n, 4),
        "avg_total_latency_s": round(total_latency / n, 4),
        "results": results
    }

    print("\n" + "=" * 70)
    print("BASELINE SUMMARY EVALUATION REPORT")
    print(f"Avg Retrieval Latency:  {report['avg_retrieval_latency_s']:.3f} s")
    print(f"Avg Generation Latency: {report['avg_generation_latency_s']:.3f} s")
    print(f"Avg Total Latency:      {report['avg_total_latency_s']:.3f} s")
    print("=" * 70)

    if output_report_path:
        output_report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to: {output_report_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Run baseline evaluation over sample research questions.")
    parser.add_argument("--top-k", type=int, default=5, help="Retrieval top-k")
    parser.add_argument("--output", type=str, default="logs/baseline_eval_report.json", help="Output report JSON path")
    args = parser.parse_args()

    out_path = PROJECT_ROOT / args.output
    run_baseline_evaluation(top_k=args.top_k, output_report_path=out_path)


if __name__ == "__main__":
    main()
