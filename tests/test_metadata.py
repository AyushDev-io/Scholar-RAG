"""Unit tests for metadata validation, vector store payloads, and dimension consistency."""
import json
import pytest
from pydantic import ValidationError

from ingestion.arxiv_client import PaperMetadata, parse_arxiv_id_and_version
from ingestion.chunker import TextChunk
from retrieval.vector_store import chunk_id_to_uuid


def test_paper_metadata_valid():
    meta = PaperMetadata(
        arxiv_id="2301.12345",
        version="v1",
        title="Attention Is All You Need",
        authors=["Ashish Vaswani", "Noam Shazeer"],
        abstract="The dominant sequence transduction models are based on complex recurrent or convolutional neural networks.",
        categories=["cs.CL", "cs.LG"],
        primary_category="cs.CL",
        published_date="2017-06-12T00:00:00Z",
        updated_date="2017-12-06T00:00:00Z",
        pdf_url="http://arxiv.org/pdf/1706.03762v7.pdf",
        doi="10.48550/arXiv.1706.03762",
        local_pdf_path="data/raw/2301.12345.pdf",
        ingestion_status="downloaded"
    )

    jsonl_line = meta.to_jsonl()
    loaded = PaperMetadata.from_jsonl(jsonl_line)
    assert loaded.arxiv_id == "2301.12345"
    assert loaded.authors == ["Ashish Vaswani", "Noam Shazeer"]
    assert loaded.primary_category == "cs.CL"
    assert loaded.ingestion_status == "downloaded"


def test_paper_metadata_required_fields():
    # Missing required field 'title' or 'abstract'
    with pytest.raises(ValidationError):
        PaperMetadata(
            arxiv_id="2301.00000",
            authors=["Author"],
            # title missing
            abstract="Some abstract",
            categories=["cs.LG"],
            primary_category="cs.LG",
            published_date="2023-01-01",
            updated_date="2023-01-01",
            pdf_url="http://arxiv.org/pdf/test"
        )


def test_parse_arxiv_id_and_version():
    base_id, version = parse_arxiv_id_and_version("2012.13391v2")
    assert base_id == "2012.13391"
    assert version == "v2"

    base_id, version = parse_arxiv_id_and_version("2305.18290")
    assert base_id == "2305.18290"
    assert version is None


def test_chunk_id_to_uuid_deterministic():
    chunk_id = "2301.12345#c0_abc123"
    uuid1 = chunk_id_to_uuid(chunk_id)
    uuid2 = chunk_id_to_uuid(chunk_id)

    assert uuid1 == uuid2
    assert len(uuid1) == 36
    # Different chunk produces different UUID
    assert uuid1 != chunk_id_to_uuid("2301.12345#c1_def456")


def test_vector_dimension_consistency():
    # Verify expected dimension for BAAI/bge-base-en-v1.5 is 768
    from configs.config import get_settings
    settings = get_settings()
    assert settings.embedding.dimension == 768

    # Mock vector check
    dummy_vector = [0.1] * 768
    assert len(dummy_vector) == settings.embedding.dimension

