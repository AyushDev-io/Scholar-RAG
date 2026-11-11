"""Unit tests for answer generation and citation extraction."""
import pytest
from generation.answer_generator import BaselineAnswerGenerator
from retrieval.dense_retriever import RetrievedChunk


def make_dummy_chunk(arxiv_id: str, title: str, section: str = "Introduction", score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{arxiv_id}#c0_abcd",
        arxiv_id=arxiv_id,
        title=title,
        authors=["Alice Smith", "Bob Jones"],
        section=section,
        page_start=1,
        page_end=2,
        chunk_index=0,
        text=f"This is sample text about {title}.",
        similarity_score=score
    )


def test_insufficient_evidence_response_has_no_citations():
    """An insufficient-evidence response must not receive automatically generated citations."""
    generator = BaselineAnswerGenerator(retriever=None, llm=None)
    chunks = [
        make_dummy_chunk("2301.00001", "Contrastive Learning Advances"),
        make_dummy_chunk("2301.00002", "Speculative Decoding in LLMs")
    ]
    answer_text = "Based on the retrieved papers, there is insufficient evidence to answer this question."

    citations = generator.extract_citations(answer_text, chunks)
    assert citations == [], f"Expected no citations for insufficient evidence, got {citations}"


def test_answer_with_valid_citations():
    """An answer referencing retrieved paper titles or arXiv IDs receives matching citations."""
    generator = BaselineAnswerGenerator(retriever=None, llm=None)
    chunks = [
        make_dummy_chunk("2301.00001", "Contrastive Learning Advances"),
        make_dummy_chunk("2301.00002", "Speculative Decoding in LLMs")
    ]
    answer_text = (
        "According to [arXiv:2301.00001], contrastive learning improves representation quality. "
        "Furthermore, Speculative Decoding in LLMs shows latency speedups."
    )

    citations = generator.extract_citations(answer_text, chunks)
    assert len(citations) == 2
    cited_ids = {c["arxiv_id"] for c in citations}
    assert cited_ids == {"2301.00001", "2301.00002"}


def test_answer_with_invalid_or_unknown_citation():
    """An answer containing an unknown citation absent from retrieved chunks is not cited."""
    generator = BaselineAnswerGenerator(retriever=None, llm=None)
    chunks = [
        make_dummy_chunk("2301.00001", "Contrastive Learning Advances")
    ]
    answer_text = "According to arXiv:9999.99999 and 'Unknown Transformer Paper', models hallucinate."

    citations = generator.extract_citations(answer_text, chunks)
    assert citations == [], f"Expected no valid citations matching retrieved chunks, got {citations}"


def test_answer_with_no_citations_and_no_retrieved_chunks():
    """An answer with empty retrieved chunks produces an empty citation list."""
    generator = BaselineAnswerGenerator(retriever=None, llm=None)
    answer_text = "General statement without any citations."

    citations = generator.extract_citations(answer_text, chunks=[])
    assert citations == []

