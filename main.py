import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import get_settings
from configs.logger import setup_logger
from ingestion.pipeline import IngestionPipeline
from scripts.build_index import main as build_index_main
from generation.answer_generator import BaselineAnswerGenerator
from evaluation.baseline_report import run_baseline_evaluation

logger = setup_logger("main")


def run_pilot():
    """Runs end-to-end pilot: ingests 30 papers, indexes them, and executes a baseline query."""
    print("=" * 70)
    print("STARTING SCHOLARRAG PILOT PIPELINE (30 PAPERS)")
    print("=" * 70)

    # 1. Ingestion
    pipeline = IngestionPipeline()
    chunks = pipeline.run_full_ingestion(limit=30)
    print(f"\n[Pilot] Ingestion finished with {len(chunks)} text chunks.")

    # 2. Index Building
    print("\n[Pilot] Building vector index...")
    from retrieval.embedder import get_embedder
    from retrieval.vector_store import QdrantVectorStore

    settings = get_settings()
    embedder = get_embedder()
    vector_store = QdrantVectorStore(
        collection_name=settings.storage.collection_name,
        vector_size=embedder.dimension
    )

    chunk_texts = [c.text for c in chunks]
    embeddings = embedder.embed_texts(chunk_texts, show_progress_bar=True)
    vector_store.insert_chunks(chunks, embeddings)
    info = vector_store.get_collection_info()
    print(f"[Pilot] Vector store populated: {info['points_count']} points.")

    # 3. Test Query
    test_q = "What is retrieval augmented generation and how does it reduce hallucination?"
    print(f"\n[Pilot] Testing baseline query: '{test_q}'")
    generator = BaselineAnswerGenerator(top_k=5)
    result = generator.answer_question(test_q)

    print("\n" + "-" * 70)
    print("PILOT GENERATED ANSWER:")
    print("-" * 70)
    print(result.answer)
    print(f"\nTotal Latency: {result.total_latency:.2f}s (Retrieval: {result.retrieval_latency:.2f}s, Generation: {result.generation_latency:.2f}s)")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="ScholarRAG - Phase 1 CLI")
    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # Pilot
    subparsers.add_parser("pilot", help="Run 30-paper pilot pipeline end-to-end")

    # Ingest
    ingest_p = subparsers.add_parser("ingest", help="Ingest papers from arXiv")
    ingest_p.add_argument("--limit", type=int, default=None, help="Paper limit")
    ingest_p.add_argument("--pilot", action="store_true", help="Ingest 30 papers")

    # Index
    subparsers.add_parser("index", help="Build vector index from parsed documents")

    # Query
    query_p = subparsers.add_parser("query", help="Query the RAG system")
    query_p.add_argument("--question", "-q", type=str, required=True, help="Question to ask")
    query_p.add_argument("--top-k", "-k", type=int, default=10, help="Number of retrieved chunks (default: 10)")
    query_p.add_argument("--rerank", action="store_true", default=False, help="Enable Cross-Encoder reranking")
    query_p.add_argument("--no-evidence", action="store_true", default=False, help="Omit detailed evidence passages")
    query_p.add_argument("--json", action="store_true", default=False, help="Output raw JSON record")

    # Evaluate
    eval_p = subparsers.add_parser("evaluate", help="Run baseline evaluation")
    eval_p.add_argument("--top-k", type=int, default=5, help="Retrieval top-k")

    args = parser.parse_args()

    if args.command == "pilot":
        run_pilot()
    elif args.command == "ingest":
        from scripts.ingest_papers import main as ingest_main
        sys.argv = [sys.argv[0]] + (["--pilot"] if args.pilot else ([] if args.limit is None else ["--limit", str(args.limit)]))
        ingest_main()
    elif args.command == "index":
        build_index_main()
    elif args.command == "query":
        from scripts.query import main as query_main
        cmd_args = [sys.argv[0], "--question", args.question, "--top-k", str(args.top_k)]
        if args.rerank:
            cmd_args.append("--rerank")
        if args.no_evidence:
            cmd_args.append("--no-evidence")
        if args.json:
            cmd_args.append("--json")
        sys.argv = cmd_args
        query_main()
    elif args.command == "evaluate":
        from evaluation.baseline_report import main as eval_main
        sys.argv = [sys.argv[0], "--top-k", str(args.top_k)]
        eval_main()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
