"""PDF parsing using PyMuPDF with heuristic section detection and page tracking."""
import json
import re
from pathlib import Path
from typing import Dict, List, Optional
import pymupdf as fitz
from pydantic import BaseModel, Field

from configs.config import get_settings
from configs.logger import setup_logger, OperationTimer
from ingestion.text_cleaner import clean_text, remove_repeated_headers_footers

logger = setup_logger("pdf_parser")

# Canonical section target list
KNOWN_SECTIONS = [
    "Abstract",
    "Introduction",
    "Related Work",
    "Methodology",
    "Experiments",
    "Results",
    "Conclusion",
    "References",
]

# Regex patterns for heuristic section detection
# Matches optional numbers (e.g. "1", "1.0", "II."), followed by section name
SECTION_PATTERNS = {
    "Abstract": re.compile(
        r"^(?:(?:\d+\.?\s+)?Abstract|A\s+B\s+S\s+T\s+R\s+A\s+C\s+T)\s*$",
        re.IGNORECASE
    ),
    "Introduction": re.compile(
        r"^(?:(?:[0-9IVXLCDM]+\.?\s+)?Introduction|I\s+N\s+T\s+R\s+O\s+D\s+U\s+C\s+T\s+I\s+O\s+N)\s*$",
        re.IGNORECASE
    ),
    "Related Work": re.compile(
        r"^(?:(?:[0-9IVXLCDM]+\.?\s+)?(?:Related\s+(?:Work|Works|Literature|Research)|Prior\s+Work))\s*$",
        re.IGNORECASE
    ),
    "Methodology": re.compile(
        r"^(?:(?:[0-9IVXLCDM]+\.?\s+)?(?:Methodology|Method|Methods|Proposed\s+(?:Method|Model|Approach|Framework)|Approach|Model\s+Architecture|Model\s+Formulation|Background|Problem\s+Formulation))\s*$",
        re.IGNORECASE
    ),
    "Experiments": re.compile(
        r"^(?:(?:[0-9IVXLCDM]+\.?\s+)?(?:Experiments|Experimental\s+(?:Setup|Settings|Design|Evaluation)|Evaluation|Empirical\s+Evaluation|Implementation\s+Details))\s*$",
        re.IGNORECASE
    ),
    "Results": re.compile(
        r"^(?:(?:[0-9IVXLCDM]+\.?\s+)?(?:Results(?:\s+(?:and|&)\s+Discussion)?|Experimental\s+Results|Findings|Discussion|Ablation\s+(?:Study|Studies)|Analysis))\s*$",
        re.IGNORECASE
    ),
    "Conclusion": re.compile(
        r"^(?:(?:[0-9IVXLCDM]+\.?\s+)?(?:Conclusion|Conclusions|Concluding\s+Remarks|Conclusion\s+and\s+Future\s+Work|Summary\s+and\s+Conclusion))\s*$",
        re.IGNORECASE
    ),
    "References": re.compile(
        r"^(?:(?:[0-9IVXLCDM]+\.?\s+)?(?:References|Bibliography|Literature\s+Cited))\s*$",
        re.IGNORECASE
    ),
}


class SectionContent(BaseModel):
    """Represents text assigned to a particular section."""
    section: str
    text: str
    page_start: int
    page_end: int


class PageContent(BaseModel):
    """Represents a single parsed page."""
    page_number: int
    raw_text: str
    cleaned_text: str


class ParsedDocument(BaseModel):
    """Structured representation of a parsed research paper PDF."""
    arxiv_id: str
    title: str
    total_pages: int
    pages: List[PageContent]
    sections: List[SectionContent]
    full_text: str
    parsing_notes: List[str] = Field(default_factory=list)

    def to_jsonl(self) -> str:
        return json.dumps(self.model_dump(), ensure_ascii=False)

    @classmethod
    def from_jsonl(cls, json_str: str) -> "ParsedDocument":
        return cls(**json.loads(json_str))


def identify_heading(line: str) -> Optional[str]:
    """Matches a line against heuristic section patterns."""
    stripped = line.strip()
    # Heading line must be reasonably short (< 80 chars) and not end with period or comma
    if not stripped or len(stripped) > 80 or stripped.endswith(".") or stripped.endswith(","):
        return None

    for section_name, pattern in SECTION_PATTERNS.items():
        if pattern.match(stripped):
            return section_name

    return None


class PDFParser:
    """Extracts text, metadata, page numbers, and sections from PDF documents."""

    def __init__(self, processed_dir: Optional[Path] = None):
        settings = get_settings()
        self.processed_dir = processed_dir or settings.storage.get_processed_dir()
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def extract_title(self, doc: fitz.Document, default_title: str = "") -> str:
        """Extracts the title from PDF metadata or page 1 largest font text block."""
        # Check metadata
        meta_title = doc.metadata.get("title", "") if doc.metadata else ""
        if meta_title and len(meta_title.strip()) > 5 and not meta_title.strip().lower().endswith(".pdf"):
            return clean_text(meta_title)

        if default_title:
            return default_title

        # Heuristic from page 1: find highest size font text span
        if len(doc) > 0:
            page = doc[0]
            blocks = page.get_text("dict").get("blocks", [])
            max_size = 0.0
            candidate_title = ""
            for b in blocks:
                if "lines" in b:
                    for line in b["lines"]:
                        for span in line.get("spans", []):
                            size = span.get("size", 0.0)
                            text = span.get("text", "").strip()
                            if size > max_size and len(text) > 4:
                                max_size = size
                                candidate_title = text

            if candidate_title:
                return clean_text(candidate_title)

        return "unknown_title"

    def parse_pdf(
        self,
        pdf_path: Path,
        arxiv_id: str,
        title: Optional[str] = None
    ) -> ParsedDocument:
        """
        Parses a PDF file into structured pages, full text, and heuristic sections.
        """
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        logger.info(
            f"Parsing PDF for {arxiv_id} from {pdf_path}",
            extra={"operation": "pdf_parse", "arxiv_id": arxiv_id, "status": "started"}
        )

        with OperationTimer(logger, "pdf_parsing", arxiv_id=arxiv_id):
            doc = fitz.open(pdf_path)
            total_pages = len(doc)

            if total_pages == 0:
                doc.close()
                raise ValueError(f"PDF has 0 pages: {pdf_path}")

            doc_title = self.extract_title(doc, default_title=title or "")

            # 1. Extract raw page texts
            raw_pages: List[str] = []
            for page_idx in range(total_pages):
                page = doc[page_idx]
                text = page.get_text("text")
                raw_pages.append(text)

            doc.close()

            # 2. Strip repeated headers and footers across pages
            deheadered_pages = remove_repeated_headers_footers(raw_pages)

            # 3. Clean page texts
            page_contents: List[PageContent] = []
            for i, deheadered in enumerate(deheadered_pages):
                page_num = i + 1
                cleaned = clean_text(deheadered)
                page_contents.append(PageContent(
                    page_number=page_num,
                    raw_text=raw_pages[i],
                    cleaned_text=cleaned
                ))

            # 4. Heuristic section segmentation
            # We track section transitions across lines and pages
            sections: List[SectionContent] = []
            current_section = "unknown"
            current_section_lines: List[str] = []
            current_section_page_start = 1
            current_section_page_end = 1
            parsing_notes: List[str] = []

            for p in page_contents:
                page_num = p.page_number
                lines = p.cleaned_text.split("\n")

                for line in lines:
                    detected = identify_heading(line)
                    if detected is not None:
                        # Flush existing section
                        if current_section_lines:
                            section_body = "\n".join(current_section_lines).strip()
                            if section_body:
                                sections.append(SectionContent(
                                    section=current_section,
                                    text=section_body,
                                    page_start=current_section_page_start,
                                    page_end=current_section_page_end
                                ))
                        current_section = detected
                        current_section_lines = []
                        current_section_page_start = page_num
                        current_section_page_end = page_num
                    else:
                        current_section_lines.append(line)
                        current_section_page_end = page_num

            # Flush remaining section
            if current_section_lines:
                section_body = "\n".join(current_section_lines).strip()
                if section_body:
                    sections.append(SectionContent(
                        section=current_section,
                        text=section_body,
                        page_start=current_section_page_start,
                        page_end=current_section_page_end
                    ))

            # If no sections could be detected at all, assign all text to "unknown"
            if not sections:
                all_text = "\n\n".join([p.cleaned_text for p in page_contents if p.cleaned_text])
                sections.append(SectionContent(
                    section="unknown",
                    text=all_text,
                    page_start=1,
                    page_end=total_pages
                ))
                parsing_notes.append("No standard section headings identified; assigned to unknown.")

            # Decision record: Note preservation of references section
            has_refs = any(s.section.lower() == "references" for s in sections)
            if has_refs:
                parsing_notes.append("Decision: Preserved References section in parsed document for citation tracing.")

            full_text = "\n\n".join([s.text for s in sections])

            parsed_doc = ParsedDocument(
                arxiv_id=arxiv_id,
                title=doc_title,
                total_pages=total_pages,
                pages=page_contents,
                sections=sections,
                full_text=full_text,
                parsing_notes=parsing_notes
            )

        logger.info(
            f"Successfully parsed {arxiv_id}: {total_pages} pages, {len(sections)} sections",
            extra={
                "operation": "pdf_parse",
                "arxiv_id": arxiv_id,
                "status": "success",
                "num_pages": total_pages,
                "num_sections": len(sections)
            }
        )
        return parsed_doc

    def save_parsed_document(self, parsed_doc: ParsedDocument) -> Path:
        """Saves a parsed document as JSONL under data/processed/{arxiv_id}.jsonl"""
        target_file = self.processed_dir / f"{parsed_doc.arxiv_id}.jsonl"
        with open(target_file, "w", encoding="utf-8") as f:
            f.write(parsed_doc.to_jsonl() + "\n")
        return target_file

    def load_parsed_document(self, arxiv_id: str) -> Optional[ParsedDocument]:
        """Loads a previously parsed document if it exists."""
        target_file = self.processed_dir / f"{arxiv_id}.jsonl"
        if target_file.exists():
            try:
                with open(target_file, "r", encoding="utf-8") as f:
                    line = f.readline().strip()
                    if line:
                        return ParsedDocument.from_jsonl(line)
            except Exception as e:
                logger.error(f"Failed to load parsed document {target_file}: {e}")
        return None
