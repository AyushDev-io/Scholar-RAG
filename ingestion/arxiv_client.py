"""ArXiv client for acquiring research papers metadata and handling pagination."""
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Generator, List, Optional, Set
import arxiv
from pydantic import BaseModel, Field

from configs.config import get_settings
from configs.logger import setup_logger

logger = setup_logger("arxiv_client")


class PaperMetadata(BaseModel):
    """Data model for paper metadata."""
    arxiv_id: str
    version: Optional[str] = None
    title: str
    authors: List[str]
    abstract: str
    categories: List[str]
    primary_category: str
    published_date: str
    updated_date: str
    pdf_url: str
    doi: Optional[str] = None
    local_pdf_path: Optional[str] = None
    ingestion_status: str = "metadata_acquired"  # metadata_acquired, downloaded, parsed, failed, indexed
    error_message: Optional[str] = None

    def to_jsonl(self) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False)

    @classmethod
    def from_jsonl(cls, json_str: str) -> "PaperMetadata":
        return cls(**json.loads(json_str))


def parse_arxiv_id_and_version(raw_id: str) -> tuple[str, Optional[str]]:
    """Extract clean base arXiv ID and optional version string (e.g. ('2012.13391', 'v2'))."""
    match = re.search(r"(\d{4}\.\d{4,5})(v\d+)?", raw_id)
    if match:
        base_id = match.group(1)
        version = match.group(2) if match.group(2) else None
        return base_id, version
    # Fallback for old style arxiv IDs: e.g. cs/0101001
    return raw_id, None


class ArxivClient:
    """Client for querying the arXiv API and persisting metadata."""

    def __init__(self, metadata_path: Optional[Path] = None):
        self.settings = get_settings()
        self.metadata_path = metadata_path or self.settings.arxiv.get_metadata_path()
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
        self._existing_ids: Set[str] = self._load_existing_ids()

    def _load_existing_ids(self) -> Set[str]:
        """Loads arXiv IDs already saved in local metadata JSONL."""
        existing = set()
        if self.metadata_path.exists():
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            meta = PaperMetadata.from_jsonl(line)
                            existing.add(meta.arxiv_id)
                        except Exception as e:
                            logger.warning(f"Error parsing existing metadata line: {e}")
        logger.info(f"Loaded {len(existing)} existing paper records from {self.metadata_path}")
        return existing

    def load_all_metadata(self) -> Dict[str, PaperMetadata]:
        """Loads all existing metadata records mapped by arxiv_id."""
        records = {}
        if self.metadata_path.exists():
            with open(self.metadata_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            meta = PaperMetadata.from_jsonl(line)
                            records[meta.arxiv_id] = meta
                        except Exception as e:
                            logger.warning(f"Error parsing metadata line: {e}")
        return records

    def save_metadata(self, metadata: PaperMetadata) -> None:
        """Appends a paper metadata record to the JSONL file."""
        with open(self.metadata_path, "a", encoding="utf-8") as f:
            f.write(metadata.to_jsonl() + "\n")
        self._existing_ids.add(metadata.arxiv_id)

    def update_metadata_status(
        self,
        arxiv_id: str,
        status: str,
        local_pdf_path: Optional[str] = None,
        error_message: Optional[str] = None
    ) -> None:
        """Updates the status and local_pdf_path of a paper in the JSONL store."""
        records = self.load_all_metadata()
        if arxiv_id in records:
            records[arxiv_id].ingestion_status = status
            if local_pdf_path:
                records[arxiv_id].local_pdf_path = local_pdf_path
            if error_message:
                records[arxiv_id].error_message = error_message
            # Rewrite metadata file
            with open(self.metadata_path, "w", encoding="utf-8") as f:
                for meta in records.values():
                    f.write(meta.to_jsonl() + "\n")

    def search_papers(
        self,
        categories: Optional[List[str]] = None,
        max_results: Optional[int] = None,
        batch_size: Optional[int] = None
    ) -> Generator[PaperMetadata, None, None]:
        """
        Queries arXiv with pagination, exponential backoff, and category filtering.
        Yields PaperMetadata objects.
        """
        cats = categories or self.settings.arxiv.categories
        limit = max_results or self.settings.arxiv.default_limit
        page_size = batch_size or self.settings.arxiv.batch_page_size
        delay_seconds = self.settings.arxiv.request_delay_seconds
        max_retries = self.settings.arxiv.max_retries
        backoff_factor = self.settings.arxiv.backoff_factor

        # Construct query: e.g. cat:cs.LG OR cat:cs.CL
        query = " OR ".join([f"cat:{cat}" for cat in cats])
        logger.info(
            f"Starting arXiv search: query='{query}', limit={limit}, page_size={page_size}",
            extra={"operation": "arxiv_search", "status": "started"}
        )

        client = arxiv.Client(
            page_size=page_size,
            delay_seconds=delay_seconds,
            num_retries=max_retries
        )

        search = arxiv.Search(
            query=query,
            max_results=limit,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending
        )

        yielded_count = 0
        retries = 0

        while yielded_count < limit:
            try:
                results_iter = client.results(search)
                for result in results_iter:
                    short_id = result.get_short_id()
                    base_id, version = parse_arxiv_id_and_version(short_id)

                    pub_date = result.published.isoformat() if result.published else ""
                    upd_date = result.updated.isoformat() if result.updated else ""

                    metadata = PaperMetadata(
                        arxiv_id=base_id,
                        version=version,
                        title=result.title.replace("\n", " ").strip(),
                        authors=[a.name for a in result.authors],
                        abstract=result.summary.strip(),
                        categories=result.categories,
                        primary_category=result.primary_category,
                        published_date=pub_date,
                        updated_date=upd_date,
                        pdf_url=result.pdf_url,
                        doi=result.doi if hasattr(result, "doi") else None,
                        local_pdf_path=None,
                        ingestion_status="metadata_acquired"
                    )

                    yield metadata
                    yielded_count += 1
                    if yielded_count >= limit:
                        break

                # Finished successfully
                break

            except arxiv.ArxivError as e:
                retries += 1
                wait_time = delay_seconds * (backoff_factor ** retries)
                logger.warning(
                    f"ArXiv API error: {e}. Retry {retries}/{max_retries} in {wait_time:.1f}s",
                    extra={"operation": "arxiv_search", "status": "retry", "error": str(e)}
                )
                if retries >= max_retries:
                    logger.error(f"ArXiv query failed after {max_retries} retries: {e}")
                    raise
                time.sleep(wait_time)
            except Exception as e:
                logger.error(f"Unexpected error during arXiv search: {e}", exc_info=True)
                raise

        logger.info(
            f"ArXiv search completed: retrieved {yielded_count} paper metadata records",
            extra={"operation": "arxiv_search", "status": "completed", "num_papers": yielded_count}
        )

