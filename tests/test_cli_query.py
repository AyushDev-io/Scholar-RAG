"""Unit tests for ScholarRAG CLI query and citation reconciliation (Phase 6B)."""
import pytest
from unittest.mock import MagicMock, patch

from retrieval.dense_retriever import RetrievedChunk
from generation.citation_validator import CitationRecord, CitationSummary
from generation.grounded_answer_generator import GroundedAnswerRecord, ContextBudgetInfo
from scripts.query import (
    ReconciledCitation,
    reconcile_citations,
    format_demo_output,
)


def create_mock_chunk(
    chunk_id: str,
    arxiv_id: str = "2401.00001",
    title: str = "Test ML Paper",
    section: str = "Introduction",
    score: float = 0.9
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        arxiv_id=arxiv_id,
        chunk_index=1,
        title=title,
        authors=["Author One", "Author Two"],
        section=section,
        page_start=1,
        page_end=2,
        text="Sample text for testing citation reconciliation.",
        similarity_score=score
    )


class TestCitationReconciliation:
    """Verifies deterministic display-layer citation reconciliation."""

    def test_reconcile_exact_aligned_match(self):
        chunks = [
            create_mock_chunk("2401.00001#c1_aaa", title="Paper A"),
            create_mock_chunk("2401.00002#c2_bbb", title="Paper B"),
        ]
        citations = [
            CitationRecord(
                raw_citation="[Doc 1 | ID: 2401.00001#c1_aaa]",
                doc_index=1,
                chunk_id="2401.00001#c1_aaa",
                level1_valid=True
            )
        ]
        reconciled = reconcile_citations(citations, chunks)
        assert len(reconciled) == 1
        rc = reconciled[0]
        assert rc.status == "VALID_ALIGNED"
        assert rc.actual_doc_index == 1
        assert rc.is_reconciled is False
        assert rc.reconciled_tag == "[Doc 1 | ID: 2401.00001#c1_aaa]"

    def test_reconcile_document_index_swap(self):
        """
        Simulates F002 / M010 defect where the model outputs Doc 3,
        but the canonical chunk ID is actually at context Doc 5.
        """
        chunks = [
            create_mock_chunk("2401.00001#c1_aaa", title="Paper A"),
            create_mock_chunk("2401.00002#c2_bbb", title="Paper B"),
            create_mock_chunk("2401.00003#c3_ccc", title="Paper C"),
            create_mock_chunk("2401.00004#c4_ddd", title="Paper D"),
            create_mock_chunk("2611.14459#c14_aef2e75c65f8ed2e", title="MathAttack"),
        ]
        citations = [
            CitationRecord(
                raw_citation="[Doc 3 | ID: 2611.14459#c14_aef2e75c65f8ed2e]",
                doc_index=3,  # Cited as Doc 3
                chunk_id="2611.14459#c14_aef2e75c65f8ed2e",
                level1_valid=False  # Validator flagged mismatch because Doc 3 != Doc 5
            )
        ]
        reconciled = reconcile_citations(citations, chunks)
        assert len(reconciled) == 1
        rc = reconciled[0]
        assert rc.status == "RECONCILED_SWAP"
        assert rc.emitted_doc_index == 3
        assert rc.actual_doc_index == 5
        assert rc.is_reconciled is True
        assert "[Doc 5 (cited as Doc 3)" in rc.reconciled_tag
        assert "2611.14459#c14_aef2e75c65f8ed2e" in rc.reconciled_tag
        assert "Model cited Doc 3, but canonical chunk ID '2611.14459#c14_aef2e75c65f8ed2e' is located at Context Doc 5" in rc.explanation

    def test_reconcile_index_only_citation(self):
        chunks = [
            create_mock_chunk("2401.00001#c1_aaa", title="Paper A"),
        ]
        citations = [
            CitationRecord(
                raw_citation="[Doc 1]",
                doc_index=1,
                chunk_id=None,
                level1_valid=True
            )
        ]
        reconciled = reconcile_citations(citations, chunks)
        assert len(reconciled) == 1
        rc = reconciled[0]
        assert rc.status == "INDEX_ONLY"
        assert rc.actual_chunk_id == "2401.00001#c1_aaa"
        assert rc.reconciled_tag == "[Doc 1 | ID: 2401.00001#c1_aaa]"
        assert rc.is_reconciled is True

    def test_reconcile_chunk_mismatch(self):
        chunks = [
            create_mock_chunk("2401.00001#c1_aaa", title="Paper A"),
        ]
        citations = [
            CitationRecord(
                raw_citation="[Doc 1 | ID: 9999.99999#fake_chunk]",
                doc_index=1,
                chunk_id="9999.99999#fake_chunk",
                level1_valid=False
            )
        ]
        reconciled = reconcile_citations(citations, chunks)
        assert len(reconciled) == 1
        rc = reconciled[0]
        assert rc.status == "CHUNK_MISMATCH"
        assert rc.is_reconciled is False
        assert "MISMATCH" in rc.reconciled_tag

    def test_reconcile_unresolved_citation(self):
        chunks = [
            create_mock_chunk("2401.00001#c1_aaa", title="Paper A"),
        ]
        citations = [
            CitationRecord(
                raw_citation="[Doc 99 | ID: 9999.99999#fake_chunk]",
                doc_index=99,
                chunk_id="9999.99999#fake_chunk",
                level1_valid=False
            )
        ]
        reconciled = reconcile_citations(citations, chunks)
        assert len(reconciled) == 1
        rc = reconciled[0]
        assert rc.status == "UNRESOLVED"
        assert rc.actual_doc_index is None


class TestDemoFormatting:
    """Verifies output presentation for answered and abstained queries."""

    def test_format_demo_output_normal(self):
        chunks = [create_mock_chunk("2401.00001#c1_aaa")]
        budget = ContextBudgetInfo(
            total_candidate_chunks=1,
            included_chunks_count=1,
            omitted_chunks_count=0,
            estimated_context_tokens=100,
            max_context_tokens=3200,
            included_chunk_ids=["2401.00001#c1_aaa"]
        )
        citation_summary = CitationSummary(
            total_citations=1,
            valid_citations_count=1,
            invalid_citations_count=0,
            citation_validity_rate=1.0,
            citation_precision=1.0,
            level2_lexical_relevance_rate=0.8,
            citations=[]
        )
        record = GroundedAnswerRecord(
            question="What is LoRA?",
            answer="LoRA freezes pre-trained weights [Doc 1 | ID: 2401.00001#c1_aaa].",
            raw_response="LoRA freezes pre-trained weights [Doc 1 | ID: 2401.00001#c1_aaa].",
            abstained=False,
            retrieved_chunks=chunks,
            context_budget=budget,
            citation_summary=citation_summary,
            retrieval_latency=0.045,
            rerank_latency=0.0,
            generation_latency=2.1,
            total_latency=2.145
        )
        reconciled = [
            ReconciledCitation(
                raw_citation="[Doc 1 | ID: 2401.00001#c1_aaa]",
                emitted_doc_index=1,
                emitted_chunk_id="2401.00001#c1_aaa",
                actual_doc_index=1,
                actual_chunk_id="2401.00001#c1_aaa",
                status="VALID_ALIGNED",
                reconciled_tag="[Doc 1 | ID: 2401.00001#c1_aaa]",
                is_reconciled=False,
                explanation="Exact match."
            )
        ]
        output = format_demo_output(record, reconciled, rerank_enabled=False, inspect_evidence=True)
        assert "SCHOLARRAG — EVALUATED HYBRID RAG OVER ML RESEARCH PAPERS" in output
        assert "[USER QUERY]" in output
        assert "What is LoRA?" in output
        assert "[RETRIEVAL SUMMARY]" in output
        assert "[GENERATED ANSWER]" in output
        assert "[CITATION AUDIT & RECONCILIATION]" in output
        assert "[EVIDENCE INSPECTION — RETRIEVED CONTEXT PASSAGES]" in output
        assert "[EXECUTION TIMERS]" in output

    def test_format_demo_output_abstained(self):
        budget = ContextBudgetInfo()
        citation_summary = CitationSummary()
        record = GroundedAnswerRecord(
            question="What is the architecture of GPT-5?",
            answer="INSUFFICIENT_EVIDENCE",
            raw_response="INSUFFICIENT_EVIDENCE",
            abstained=True,
            refusal_reason="INSUFFICIENT_EVIDENCE",
            retrieved_chunks=[],
            context_budget=budget,
            citation_summary=citation_summary,
            retrieval_latency=0.035,
            rerank_latency=0.0,
            generation_latency=0.25,
            total_latency=0.285
        )
        output = format_demo_output(record, [], rerank_enabled=False, inspect_evidence=False)
        assert "ABSTENTION NOTICE" in output
        assert "INSUFFICIENT_EVIDENCE" in output
        assert "Query abstained: No citations evaluated or expected." in output

