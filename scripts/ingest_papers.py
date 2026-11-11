"""Script to ingest research papers from arXiv."""
import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import get_settings
from configs.logger import setup_logger
from ingestion.pipeline import IngestionPipeline

logger = setup_logger("ingest_papers_script")


def main():
    parser = argparse.ArgumentParser(description="Ingest arXiv research papers for ScholarRAG.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of papers to ingest (default from settings: 2000, pilot: 30)"
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run pilot ingestion of 30 papers"
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="arXiv category codes to search (e.g. cs.LG cs.CL)"
    )

    args = parser.parse_args()
    settings = get_settings()

    target_limit = 30 if args.pilot else (args.limit or settings.arxiv.default_limit)
    categories = args.categories or settings.arxiv.categories

    print("=" * 60)
    print(f"ScholarRAG Data Ingestion (Target Limit: {target_limit}, Categories: {categories})")
    print("=" * 60)

    pipeline = IngestionPipeline()
    chunks = pipeline.run_full_ingestion(categories=categories, limit=target_limit)

    print("\n" + "=" * 60)
    print("Ingestion Summary:")
    print(f"- Processed Papers Target: {target_limit}")
    print(f"- Total Chunks Produced:   {len(chunks)}")
    print(f"- Metadata file:          {settings.arxiv.get_metadata_path()}")
    print(f"- Raw PDFs directory:     {settings.storage.get_raw_pdf_dir()}")
    print(f"- Processed directory:    {settings.storage.get_processed_dir()}")
    print("=" * 60)


if __name__ == "__main__":
    main()

