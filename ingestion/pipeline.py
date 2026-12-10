"""End-to-end ingestion pipeline orchestrating fetch, download, parse, and chunk."""
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm

from configs.config import get_settings
from configs.logger import setup_logger
from ingestion.arxiv_client import ArxivClient, PaperMetadata
from ingestion.downloader import PDFDownloader
from ingestion.pdf_parser import PDFParser, ParsedDocument
from ingestion.chunker import TokenChunker, TextChunk

logger = setup_logger("ingestion_pipeline")


class IngestionPipeline:
    """Manages the full pipeline from raw paper discovery to chunk creation."""

    def __init__(
        self,
        arxiv_client: Optional[ArxivClient] = None,
        downloader: Optional[PDFDownloader] = None,
        parser: Optional[PDFParser] = None,
        chunker: Optional[TokenChunker] = None
    ):
        self.settings = get_settings()
        self.client = arxiv_client or ArxivClient()
        self.downloader = downloader or PDFDownloader()
        self.parser = parser or PDFParser()
        self.chunker = chunker or TokenChunker()

    def run_acquisition(
        self,
        categories: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> List[PaperMetadata]:
        """Queries arXiv and records metadata for new papers."""
        logger.info("Starting arXiv metadata acquisition...")
        metadata_list: List[PaperMetadata] = []
        existing_records = self.client.load_all_metadata()

        for meta in self.client.search_papers(categories=categories, max_results=limit):
            if meta.arxiv_id in existing_records:
                # Use existing record to preserve download status
                metadata_list.append(existing_records[meta.arxiv_id])
            else:
                self.client.save_metadata(meta)
                metadata_list.append(meta)

        logger.info(f"Acquisition finished. {len(metadata_list)} papers in metadata index.")
        return metadata_list

    def run_download(self, metadata_list: List[PaperMetadata]) -> List[PaperMetadata]:
        """Downloads PDFs for acquired papers."""
        logger.info(f"Starting PDF download for {len(metadata_list)} papers...")
        downloaded_meta: List[PaperMetadata] = []

        for meta in tqdm(metadata_list, desc="Downloading PDFs"):
            success, path, err = self.downloader.download_pdf(meta)
            if success and path:
                meta.local_pdf_path = str(path)
                meta.ingestion_status = "downloaded"
                self.client.update_metadata_status(meta.arxiv_id, "downloaded", local_pdf_path=str(path))
                downloaded_meta.append(meta)
            else:
                meta.ingestion_status = "failed"
                meta.error_message = err
                self.client.update_metadata_status(meta.arxiv_id, "failed", error_message=err)
                logger.warning(f"Download failed for {meta.arxiv_id}: {err}")

        logger.info(f"Downloaded {len(downloaded_meta)}/{len(metadata_list)} PDFs successfully.")
        return downloaded_meta

    def process_single_paper(self, metadata: PaperMetadata) -> tuple[Optional[ParsedDocument], List[TextChunk]]:
        """Parses and chunks a single paper."""
        if not metadata.local_pdf_path:
            logger.error(f"Paper {metadata.arxiv_id} has no local_pdf_path")
            return None, []

        pdf_path = Path(metadata.local_pdf_path)
        if not pdf_path.exists():
            logger.error(f"File not found on disk for {metadata.arxiv_id}: {pdf_path}")
            return None, []

        try:
            parsed_doc = self.parser.parse_pdf(
                pdf_path=pdf_path,
                arxiv_id=metadata.arxiv_id,
                title=metadata.title
            )
            self.parser.save_parsed_document(parsed_doc)
            chunks = self.chunker.chunk_document(parsed_doc, metadata=metadata)
            self.client.update_metadata_status(metadata.arxiv_id, "parsed", local_pdf_path=str(pdf_path))
            return parsed_doc, chunks
        except Exception as e:
            logger.error(f"Error parsing/chunking {metadata.arxiv_id}: {e}", exc_info=True)
            self.client.update_metadata_status(metadata.arxiv_id, "failed", error_message=str(e))
            return None, []

    def run_full_ingestion(
        self,
        categories: Optional[List[str]] = None,
        limit: Optional[int] = None
    ) -> List[TextChunk]:
        """
        Executes full acquisition -> download -> parse -> chunk pipeline.
        Returns all generated chunks.
        """
        papers = self.run_acquisition(categories=categories, limit=limit)
        downloaded = self.run_download(papers)

        all_chunks: List[TextChunk] = []
        logger.info(f"Parsing and chunking {len(downloaded)} papers...")

        for meta in tqdm(downloaded, desc="Parsing & Chunking"):
            _, chunks = self.process_single_paper(meta)
            if chunks:
                all_chunks.extend(chunks)

        logger.info(
            f"Ingestion pipeline complete: {len(all_chunks)} chunks generated from {len(downloaded)} papers",
            extra={
                "operation": "full_ingestion",
                "status": "completed",
                "num_papers": len(downloaded),
                "num_chunks": len(all_chunks)
            }
        )
        return all_chunks


def run_ingest(
    limit: Optional[int] = None,
    pilot: bool = False,
    categories: Optional[List[str]] = None
) -> List[TextChunk]:
    """Runs paper ingestion with summary output for CLI callers."""
    settings = get_settings()
    target_limit = 30 if pilot else (limit or settings.arxiv.default_limit)
    target_categories = categories or settings.arxiv.categories

    print("=" * 60)
    print(f"ScholarRAG Data Ingestion (Target Limit: {target_limit}, Categories: {target_categories})")
    print("=" * 60)

    pipeline = IngestionPipeline()
    chunks = pipeline.run_full_ingestion(categories=target_categories, limit=target_limit)

    print("\n" + "=" * 60)
    print("Ingestion Summary:")
    print(f"- Processed Papers Target: {target_limit}")
    print(f"- Total Chunks Produced:   {len(chunks)}")
    print(f"- Metadata file:          {settings.arxiv.get_metadata_path()}")
    print(f"- Raw PDFs directory:     {settings.storage.get_raw_pdf_dir()}")
    print(f"- Processed directory:    {settings.storage.get_processed_dir()}")
    print("=" * 60)
    return chunks


