"""Reliable PDF downloader with validation, checkpointing, and retry logic."""
import json
import time
from pathlib import Path
from typing import Dict, Optional
import requests
import pymupdf as fitz

from configs.config import get_settings
from configs.logger import setup_logger, OperationTimer
from ingestion.arxiv_client import PaperMetadata

logger = setup_logger("pdf_downloader")


class CheckpointManager:
    """Tracks downloaded files and failures persistently."""

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = checkpoint_path
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        self.data: Dict[str, Dict] = self._load()

    def _load(self) -> Dict[str, Dict]:
        if self.checkpoint_path.exists():
            try:
                with open(self.checkpoint_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load checkpoint file {self.checkpoint_path}: {e}")
        return {"downloaded": {}, "failed": {}}

    def save(self) -> None:
        try:
            with open(self.checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save checkpoint: {e}")

    def record_success(self, arxiv_id: str, path: str, file_size: int) -> None:
        self.data.setdefault("downloaded", {})[arxiv_id] = {
            "path": path,
            "file_size": file_size,
            "timestamp": time.time()
        }
        # If previously failed, remove from failed
        if arxiv_id in self.data.get("failed", {}):
            del self.data["failed"][arxiv_id]
        self.save()

    def record_failure(self, arxiv_id: str, error: str) -> None:
        self.data.setdefault("failed", {})[arxiv_id] = {
            "error": error,
            "timestamp": time.time()
        }
        self.save()


class PDFDownloader:
    """Downloads arXiv PDFs safely with validation and rate limiting."""

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        checkpoint_path: Optional[Path] = None,
        request_delay: float = 2.0,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        timeout: int = 30
    ):
        settings = get_settings()
        self.output_dir = output_dir or settings.storage.get_raw_pdf_dir()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        cp_path = checkpoint_path or settings.arxiv.get_checkpoint_path()
        self.checkpoint = CheckpointManager(cp_path)

        self.request_delay = request_delay
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "ScholarRAG-Research-Bot/1.0 (academic research; mailto:scholar-rag@example.com)"
        })

    def validate_pdf(self, file_path: Path) -> tuple[bool, Optional[str]]:
        """
        Validates that the file exists, has a PDF magic header, non-zero size,
        and can be parsed by PyMuPDF without corruption.
        """
        if not file_path.exists():
            return False, "File does not exist"

        file_size = file_path.stat().st_size
        if file_size < 100:  # Valid PDFs are almost always at least a few KB
            return False, f"File size too small ({file_size} bytes)"

        # Check %PDF- magic bytes
        try:
            with open(file_path, "rb") as f:
                header = f.read(5)
                if not header.startswith(b"%PDF-"):
                    return False, f"Invalid header: {header[:10]!r}"
        except Exception as e:
            return False, f"Could not read file header: {e}"

        # Check if PyMuPDF can open and read page count
        try:
            doc = fitz.open(file_path)
            page_count = len(doc)
            doc.close()
            if page_count < 1:
                return False, "PDF contains 0 pages"
        except Exception as e:
            return False, f"PyMuPDF failed to open document: {e}"

        return True, None

    def _attempt_download(
        self,
        pdf_url: str,
        temp_path: Path,
        target_path: Path,
        arxiv_id: str,
    ) -> tuple[bool, Optional[str]]:
        """Executes a single HTTP download + validation attempt."""
        try:
            with OperationTimer(logger, "download_pdf_request", arxiv_id=arxiv_id):
                response = self.session.get(pdf_url, stream=True, timeout=self.timeout)

            if response.status_code != 200:
                error_msg = f"HTTP {response.status_code} received from {pdf_url}"
                logger.warning(f"Download HTTP error for {arxiv_id}: {error_msg}")
                return False, error_msg

            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            is_valid, reason = self.validate_pdf(temp_path)
            if not is_valid:
                if temp_path.exists():
                    temp_path.unlink()
                logger.warning(f"Validation failed for {arxiv_id}: {reason}")
                return False, f"Downloaded file failed validation: {reason}"

            if target_path.exists():
                target_path.unlink()
            temp_path.rename(target_path)
            return True, None

        except Exception as e:
            logger.warning(f"Download exception for {arxiv_id}: {e}")
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except Exception:
                    pass
            return False, f"Exception during download: {e}"

    def download_pdf(self, metadata: PaperMetadata, overwrite: bool = False) -> tuple[bool, Optional[Path], Optional[str]]:
        """
        Downloads a paper's PDF if not already present and valid.
        Returns (success, path, error_message).
        """
        arxiv_id = metadata.arxiv_id
        target_path = self.output_dir / f"{arxiv_id}.pdf"

        if not overwrite and target_path.exists():
            is_valid, reason = self.validate_pdf(target_path)
            if is_valid:
                logger.info(
                    f"Paper {arxiv_id} already exists and is valid at {target_path}",
                    extra={"operation": "pdf_download", "arxiv_id": arxiv_id, "status": "skipped_existing"}
                )
                self.checkpoint.record_success(arxiv_id, str(target_path), target_path.stat().st_size)
                return True, target_path, None
            logger.warning(
                f"Existing PDF {target_path} is invalid ({reason}). Re-downloading...",
                extra={"operation": "pdf_download", "arxiv_id": arxiv_id, "status": "corrupt_re_download"}
            )

        pdf_url = metadata.pdf_url if metadata.pdf_url.endswith(".pdf") else f"{metadata.pdf_url}.pdf"
        temp_path = self.output_dir / f"{arxiv_id}.tmp.pdf"
        error_msg = "Unknown download error"

        for attempt in range(1, self.max_retries + 1):
            ok, err = self._attempt_download(pdf_url, temp_path, target_path, arxiv_id)
            if ok:
                file_size = target_path.stat().st_size
                self.checkpoint.record_success(arxiv_id, str(target_path), file_size)
                logger.info(
                    f"Downloaded and validated {arxiv_id} ({file_size} bytes)",
                    extra={"operation": "pdf_download", "arxiv_id": arxiv_id, "status": "success"}
                )
                time.sleep(self.request_delay)
                return True, target_path, None

            error_msg = err or error_msg
            if attempt < self.max_retries:
                wait_time = self.request_delay * (self.backoff_factor ** attempt)
                logger.info(f"Retrying download for {arxiv_id} in {wait_time:.1f}s (Attempt {attempt}/{self.max_retries})")
                time.sleep(wait_time)

        self.checkpoint.record_failure(arxiv_id, error_msg)
        logger.error(
            f"Failed to download PDF for {arxiv_id} after {self.max_retries} attempts: {error_msg}",
            extra={"operation": "pdf_download", "arxiv_id": arxiv_id, "status": "failed", "error": error_msg}
        )
        return False, None, error_msg
