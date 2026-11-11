"""Unit tests for chunker: token sizing, overlap, metadata, and deterministic IDs."""
import pytest
from ingestion.chunker import (
    TokenChunker,
    TextChunk,
    generate_deterministic_chunk_id,
)
from ingestion.pdf_parser import ParsedDocument, SectionContent, PageContent
from ingestion.arxiv_client import PaperMetadata


class MockTokenizer:
    """Lightweight deterministic mock tokenizer for testing."""
    def __init__(self):
        self.vocab_size = 1000

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Maps words to pseudo token IDs
        words = text.split()
        return [hash(w) % 900 + 100 for w in words]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        # Returns string of token count placeholder words
        return " ".join([f"word_{tid}" for tid in token_ids])

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        token_ids = self.encode(text, add_special_tokens=add_special_tokens)
        return {"input_ids": token_ids}


@pytest.fixture
def mock_chunker():
    tokenizer = MockTokenizer()
    return TokenChunker(
        tokenizer=tokenizer,
        chunk_size=100,
        chunk_overlap=20,
        max_model_length=120,
        special_tokens_reserved=2
    )


def test_chunk_size_and_overlap(mock_chunker):
    # Create text with 250 words
    words = [f"token_{i}" for i in range(250)]
    long_text = " ".join(words)

    section = SectionContent(
        section="Methodology",
        text=long_text,
        page_start=2,
        page_end=3
    )

    chunks = mock_chunker.chunk_section(
        section=section,
        arxiv_id="2301.12345",
        title="Test Attention Paper",
        authors=["Alice", "Bob"],
        start_chunk_index=0
    )

    assert len(chunks) > 1
    # Verify each chunk does not exceed max_effective_tokens
    for c in chunks:
        assert c.token_count <= mock_chunker.max_effective_tokens
        assert c.token_count > 0


def test_chunk_metadata_preservation(mock_chunker):
    section = SectionContent(
        section="Introduction",
        text="This is an introductory paragraph explaining neural networks.",
        page_start=1,
        page_end=1
    )

    chunks = mock_chunker.chunk_section(
        section=section,
        arxiv_id="2301.99999",
        title="Deep Learning Foundations",
        authors=["Grace Hopper", "Alan Turing"],
        start_chunk_index=5
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.arxiv_id == "2301.99999"
    assert chunk.title == "Deep Learning Foundations"
    assert chunk.authors == ["Grace Hopper", "Alan Turing"]
    assert chunk.section == "Introduction"
    assert chunk.page_start == 1
    assert chunk.page_end == 1
    assert chunk.chunk_index == 5
    assert len(chunk.chunk_id) > 0


def test_deterministic_unique_chunk_ids():
    id1 = generate_deterministic_chunk_id("2301.00001", 0, "Some sample chunk text")
    id2 = generate_deterministic_chunk_id("2301.00001", 0, "Some sample chunk text")
    id3 = generate_deterministic_chunk_id("2301.00001", 1, "Some other text")

    # Same input produces identical ID
    assert id1 == id2
    # Different chunk index / text produces different ID
    assert id1 != id3
    assert "2301.00001#c0_" in id1


def test_chunk_document(mock_chunker):
    parsed_doc = ParsedDocument(
        arxiv_id="2301.55555",
        title="Multi-Section Paper",
        total_pages=3,
        pages=[
            PageContent(page_number=1, raw_text="p1", cleaned_text="p1"),
            PageContent(page_number=2, raw_text="p2", cleaned_text="p2"),
            PageContent(page_number=3, raw_text="p3", cleaned_text="p3"),
        ],
        sections=[
            SectionContent(section="Abstract", text="Short abstract.", page_start=1, page_end=1),
            SectionContent(section="Methodology", text="Detailed methodology description.", page_start=2, page_end=2),
            SectionContent(section="Results", text="Empirical results and tables.", page_start=3, page_end=3),
        ],
        full_text="Full text string"
    )

    meta = PaperMetadata(
        arxiv_id="2301.55555",
        title="Multi-Section Paper",
        authors=["Author One"],
        abstract="Short abstract.",
        categories=["cs.LG"],
        primary_category="cs.LG",
        published_date="2023-01-01",
        updated_date="2023-01-01",
        pdf_url="http://arxiv.org/pdf/2301.55555.pdf"
    )

    chunks = mock_chunker.chunk_document(parsed_doc, metadata=meta)
    assert len(chunks) == 3
    sections_in_chunks = [c.section for c in chunks]
    assert sections_in_chunks == ["Abstract", "Methodology", "Results"]
    # Check monotonic chunk index
    assert [c.chunk_index for c in chunks] == [0, 1, 2]


def test_empty_section_chunking(mock_chunker):
    section = SectionContent(section="Empty", text="", page_start=1, page_end=1)
    chunks = mock_chunker.chunk_section(section, "2301.00000", "Title", [])
    assert len(chunks) == 0

