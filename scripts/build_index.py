"""Script to embed text chunks and build Qdrant vector index."""
import argparse
import sys
import time
from pathlib import Path
from typing import List
from tqdm import tqdm

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import get_settings
from configs.logger import setup_logger
from ingestion.arxiv_client import ArxivClient
from ingestion.chunker import TokenChunker, TextChunk
from ingestion.pdf_parser import PDFParser
from retrieval.embedder import get_embedder
from retrieval.vector_store import QdrantVectorStore

logger = setup_logger("build_index_script")


def index_chunks(
    chunks: List[TextChunk],
    collection_name: str | None = None,
    batch_size: int | None = None,
) -> dict:
    """Embeds text chunks and upserts them into Qdrant, returning collection info."""
    settings = get_settings()
    target_collection = collection_name or settings.storage.collection_name

    embedder = get_embedder()
    if batch_size:
        embedder.batch_size = batch_size

    vector_store = QdrantVectorStore(
        collection_name=target_collection,
        vector_size=embedder.dimension
    )

    print(f"Generating embeddings using '{embedder.model_name}' on {embedder.device}...")
    chunk_texts = [c.text for c in chunks]

    start_embed = time.perf_counter()
    embeddings = embedder.embed_texts(chunk_texts, show_progress_bar=True)
    embed_duration = time.perf_counter() - start_embed
    print(f"Embedding finished in {embed_duration:.2f}s ({len(chunk_texts)/max(embed_duration, 0.001):.1f} chunks/sec)")

    print(f"Upserting {len(chunks)} vectors to Qdrant collection '{target_collection}'...")
    vector_store.insert_chunks(chunks, embeddings)

    return vector_store.get_collection_info()


def main():
    parser = argparse.ArgumentParser(description="Build Qdrant vector index from parsed documents.")
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Qdrant collection name (default from settings)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for embedding inference"
    )

    args = parser.parse_args()
    settings = get_settings()

    collection_name = args.collection or settings.storage.collection_name
    processed_dir = settings.storage.get_processed_dir()
    metadata_client = ArxivClient()
    all_metadata = metadata_client.load_all_metadata()

    print("=" * 60)
    print(f"Building ScholarRAG Vector Index (Collection: '{collection_name}')")
    print("=" * 60)

    # 1. Collect all parsed documents
    jsonl_files = list(processed_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"Error: No parsed documents found in {processed_dir}. Run `python main.py ingest` first.")
        sys.exit(1)

    print(f"Found {len(jsonl_files)} parsed paper files in {processed_dir}")

    parser_obj = PDFParser()
    chunker = TokenChunker()
    all_chunks: List[TextChunk] = []

    for file_path in tqdm(jsonl_files, desc="Loading chunks from parsed papers"):
        arxiv_id = file_path.stem
        parsed_doc = parser_obj.load_parsed_document(arxiv_id)
        if parsed_doc:
            meta = all_metadata.get(arxiv_id)
            chunks = chunker.chunk_document(parsed_doc, metadata=meta)
            all_chunks.extend(chunks)

    if not all_chunks:
        print("No chunks could be generated. Check input files.")
        sys.exit(1)

    print(f"Total chunks prepared for indexing: {len(all_chunks)}")

    # 2. Generate embeddings and insert into Qdrant
    info = index_chunks(all_chunks, collection_name=collection_name, batch_size=args.batch_size)

    # 3. Collection summary
    print("\n" + "=" * 60)
    print("Index Building Complete!")
    print(f"- Collection Name:  {info['name']}")
    print(f"- Total Vectors:    {info['points_count']}")
    print(f"- Vector Dimension: {info['vector_size']}")
    print(f"- Qdrant Storage:   {settings.storage.get_qdrant_path()}")
    print("=" * 60)


if __name__ == "__main__":
    main()

