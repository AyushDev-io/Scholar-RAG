"""Data ingestion pipeline components for ScholarRAG."""
from .arxiv_client import ArxivClient, PaperMetadata
from .downloader import PDFDownloader
from .pdf_parser import PDFParser, ParsedDocument
from .text_cleaner import clean_text, normalize_whitespace
from .chunker import TokenChunker, TextChunk
from .pipeline import IngestionPipeline

__all__ = [
    "ArxivClient",
    "PaperMetadata",
    "PDFDownloader",
    "PDFParser",
    "ParsedDocument",
    "clean_text",
    "normalize_whitespace",
    "TokenChunker",
    "TextChunk",
    "IngestionPipeline",
]

