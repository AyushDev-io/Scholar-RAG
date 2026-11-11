"""Fixed-size token-based chunking preserving section and paper metadata."""
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from configs.config import get_settings
from configs.logger import setup_logger
from ingestion.arxiv_client import PaperMetadata
from ingestion.pdf_parser import ParsedDocument, SectionContent

logger = setup_logger("chunker")


class TextChunk(BaseModel):
    """Data model for an indexed text chunk."""
    chunk_id: str
    arxiv_id: str
    title: str
    authors: List[str]
    section: str
    page_start: int
    page_end: int
    chunk_index: int
    text: str
    token_count: int

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TextChunk":
        return cls(**data)


def generate_deterministic_chunk_id(arxiv_id: str, chunk_index: int, text: str) -> str:
    """Generates a reproducible, collision-free unique chunk ID."""
    payload = f"{arxiv_id}:{chunk_index}:{text[:64]}"
    hash_digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{arxiv_id}#c{chunk_index}_{hash_digest}"


class TokenChunker:
    """Token-based chunker using the embedding model's tokenizer."""

    def __init__(
        self,
        tokenizer: Optional[Any] = None,
        model_name: Optional[str] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        max_model_length: int = 512,
        special_tokens_reserved: int = 2
    ):
        settings = get_settings()
        self.chunk_size = chunk_size or settings.chunking.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunking.chunk_overlap
        self.max_effective_tokens = min(self.chunk_size, max_model_length - special_tokens_reserved)
        self.step_size = max(1, self.max_effective_tokens - self.chunk_overlap)

        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            model = model_name or settings.embedding.model_name
            try:
                from transformers import AutoTokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(model)
            except Exception as e:
                logger.warning(f"Could not load HuggingFace tokenizer '{model}': {e}. Using fallback character tokenizer.")
                self.tokenizer = None

    def count_tokens(self, text: str) -> int:
        """Returns token count using tokenizer or whitespace fallback."""
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        return len(text.split())

    def _chunk_tokens(self, tokens: List[int]) -> List[List[int]]:
        """Splits token IDs into sliding window slices with overlap."""
        if not tokens:
            return []

        chunks = []
        start = 0
        total_tokens = len(tokens)

        while start < total_tokens:
            end = min(start + self.max_effective_tokens, total_tokens)
            chunk_slice = tokens[start:end]
            chunks.append(chunk_slice)
            if end >= total_tokens:
                break
            start += self.step_size

        return chunks

    def chunk_section(
        self,
        section: SectionContent,
        arxiv_id: str,
        title: str,
        authors: List[str],
        start_chunk_index: int = 0
    ) -> List[TextChunk]:
        """Chunks a single section while preserving metadata and boundary tracking."""
        raw_text = section.text.strip()
        if not raw_text:
            return []

        result_chunks: List[TextChunk] = []

        if self.tokenizer is not None:
            # Tokenize whole section text
            encoding = self.tokenizer(
                raw_text,
                add_special_tokens=False,
                return_offsets_mapping=False
            )
            token_ids = encoding["input_ids"]

            if not token_ids:
                return []

            token_slices = self._chunk_tokens(token_ids)
            for idx, token_slice in enumerate(token_slices):
                chunk_text = self.tokenizer.decode(token_slice, skip_special_tokens=True).strip()
                if not chunk_text:
                    continue

                chunk_idx = start_chunk_index + idx
                chunk_id = generate_deterministic_chunk_id(arxiv_id, chunk_idx, chunk_text)

                result_chunks.append(TextChunk(
                    chunk_id=chunk_id,
                    arxiv_id=arxiv_id,
                    title=title,
                    authors=authors,
                    section=section.section,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    chunk_index=chunk_idx,
                    text=chunk_text,
                    token_count=len(token_slice)
                ))
        else:
            # Fallback word-level sliding window
            words = raw_text.split()
            word_step = max(1, self.chunk_size - self.chunk_overlap)
            idx = 0
            for start in range(0, len(words), word_step):
                chunk_words = words[start:start + self.chunk_size]
                chunk_text = " ".join(chunk_words)
                chunk_idx = start_chunk_index + idx
                chunk_id = generate_deterministic_chunk_id(arxiv_id, chunk_idx, chunk_text)

                result_chunks.append(TextChunk(
                    chunk_id=chunk_id,
                    arxiv_id=arxiv_id,
                    title=title,
                    authors=authors,
                    section=section.section,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    chunk_index=chunk_idx,
                    text=chunk_text,
                    token_count=len(chunk_words)
                ))
                idx += 1
                if start + self.chunk_size >= len(words):
                    break

        return result_chunks

    def chunk_document(
        self,
        parsed_doc: ParsedDocument,
        metadata: Optional[PaperMetadata] = None
    ) -> List[TextChunk]:
        """
        Chunks all sections of a parsed document and maintains global chunk numbering.
        """
        all_chunks: List[TextChunk] = []
        authors = metadata.authors if metadata else []
        title = metadata.title if metadata else parsed_doc.title

        chunk_counter = 0
        for section in parsed_doc.sections:
            section_chunks = self.chunk_section(
                section=section,
                arxiv_id=parsed_doc.arxiv_id,
                title=title,
                authors=authors,
                start_chunk_index=chunk_counter
            )
            all_chunks.extend(section_chunks)
            chunk_counter += len(section_chunks)

        logger.info(
            f"Chunked document {parsed_doc.arxiv_id} into {len(all_chunks)} chunks",
            extra={
                "operation": "document_chunking",
                "arxiv_id": parsed_doc.arxiv_id,
                "status": "success",
                "num_chunks": len(all_chunks)
            }
        )
        return all_chunks

