"""Interactive and CLI query interface for ScholarRAG."""
import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import get_settings
from configs.logger import setup_logger
from generation.answer_generator import BaselineAnswerGenerator

logger = setup_logger("query_script")


def main():
    parser = argparse.ArgumentParser(description="Query ScholarRAG baseline QA over research papers.")
    parser.add_argument(
        "--question",
        "-q",
        type=str,
        required=True,
        help="Research question to answer from the indexed papers"
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=5,
        help="Number of retrieved chunks (default: 5)"
    )

    args = parser.parse_args()
    question = args.question.strip()

    generator = BaselineAnswerGenerator(top_k=args.top_k)
    result = generator.answer_question(question, top_k=args.top_k)

    print("\n" + "=" * 70)
    print("SCHOLARRAG BASELINE QA REPORT")
    print("=" * 70)
    print(f"USER QUESTION: {result.question}\n")

    print("RETRIEVED CONTEXT CHUNKS:")
    print("-" * 70)
    for i, chunk in enumerate(result.retrieved_chunks, 1):
        print(f"[{i}] Paper Title: {chunk.title}")
        print(f"    arXiv ID:    {chunk.arxiv_id}")
        print(f"    Section:     {chunk.section} (Pages {chunk.page_start}-{chunk.page_end})")
        print(f"    Similarity:  {chunk.similarity_score:.4f}")
        preview = chunk.text[:150].replace("\n", " ") + "..."
        print(f"    Text:        \"{preview}\"")
        print()

    print("=" * 70)
    print("GENERATED ANSWER:")
    print("-" * 70)
    print(result.answer)
    print()

    print("CITATIONS RECORDED:")
    print("-" * 70)
    if result.citations:
        for c in result.citations:
            print(f"- {c.get('title')} (arXiv:{c.get('arxiv_id')}, Section: {c.get('section')}, Score: {c.get('similarity_score')})")
    else:
        print("No explicit citations found in response.")
    print()

    print("LATENCY METRICS:")
    print("-" * 70)
    print(f"Retrieval Latency:  {result.retrieval_latency:.3f} s")
    print(f"Generation Latency: {result.generation_latency:.3f} s")
    print(f"Total Latency:      {result.total_latency:.3f} s")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

