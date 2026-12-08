"""Unit tests for ScholarRAG Streamlit Frontend components and health checks (Phase 7B)."""
import pytest
from unittest.mock import MagicMock, patch

from retrieval.dense_retriever import RetrievedChunk
from generation.citation_validator import CitationRecord, CitationSummary
from generation.grounded_answer_generator import GroundedAnswerRecord, ContextBudgetInfo
from scripts.query import ReconciledCitation, reconcile_citations
from ui.health import check_ollama_status, check_qdrant_status, check_bm25_status
from ui.components import (
    render_header,
    render_pipeline_bar,
    render_kpi_bar,
    render_answer_section,
    render_evidence_explorer,
    render_retrieval_inspector,
    render_performance_panel,
)


def create_sample_chunk(cid: str = "2401.00001#c1_aaa", score: float = 0.85) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        arxiv_id="2401.00001",
        chunk_index=1,
        title="Sample Machine Learning Paper",
        authors=["Author A", "Author B"],
        section="1 Introduction",
        page_start=1,
        page_end=2,
        text="Sample text for evidence explorer test.",
        similarity_score=score
    )


class TestFrontendHealthChecks:
    """Verifies non-blocking, safe health checking for Ollama and Qdrant."""

    @patch("requests.get")
    def test_ollama_status_online_with_target_model(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "models": [{"name": "qwen2.5:3b:latest"}, {"name": "nomic-embed-text:latest"}]
        }
        mock_get.return_value = mock_resp

        status = check_ollama_status(model_name="qwen2.5:3b")
        assert status["available"] is True
        assert status["model_available"] is True
        assert "ready" in status["message"]

    @patch("requests.get")
    def test_ollama_status_online_model_missing(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "models": [{"name": "llama3:latest"}]
        }
        mock_get.return_value = mock_resp

        status = check_ollama_status(model_name="qwen2.5:3b")
        assert status["available"] is True
        assert status["model_available"] is False
        assert "missing" in status["message"]

    @patch("requests.get", side_effect=Exception("Connection refused"))
    def test_ollama_status_offline_graceful(self, mock_get):
        status = check_ollama_status()
        assert status["available"] is False
        assert status["model_available"] is False
        assert status["message"] == "Ollama service offline"

    def test_qdrant_status_safely_evaluates(self):
        # Path existence check
        status = check_qdrant_status()
        assert "available" in status
        assert "points_count" in status
        assert isinstance(status["message"], str)

    def test_bm25_status_safely_evaluates(self):
        status = check_bm25_status()
        assert "available" in status
        assert isinstance(status["message"], str)


class TestFrontendComponents:
    """Verifies rendering components execute without raising exceptions."""

    def test_render_components_normal_record(self):
        chunks = [create_sample_chunk("2401.00001#c1_aaa")]
        budget = ContextBudgetInfo(
            total_candidate_chunks=1,
            included_chunks_count=1,
            omitted_chunks_count=0,
            estimated_context_tokens=150,
            max_context_tokens=3200,
            included_chunk_ids=["2401.00001#c1_aaa"]
        )
        citation_summary = CitationSummary(
            total_citations=1,
            valid_citations_count=1,
            invalid_citations_count=0,
            citation_validity_rate=1.0,
            citation_precision=1.0,
            level2_lexical_relevance_rate=0.75,
            citations=[]
        )
        record = GroundedAnswerRecord(
            question="What is LoRA?",
            answer="LoRA reduces fine-tuning parameters [Doc 1 | ID: 2401.00001#c1_aaa].",
            raw_response="LoRA reduces fine-tuning parameters [Doc 1 | ID: 2401.00001#c1_aaa].",
            abstained=False,
            retrieved_chunks=chunks,
            context_budget=budget,
            citation_summary=citation_summary,
            retrieval_latency=0.045,
            rerank_latency=0.0,
            generation_latency=18.5,
            total_latency=18.545
        )
        reconciled = reconcile_citations([], chunks)

        # Mock streamlit rendering context
        with patch("streamlit.markdown") as mock_md, \
             patch("streamlit.metric") as mock_metric, \
             patch("streamlit.table") as mock_table, \
             patch("streamlit.expander") as mock_expander, \
             patch("streamlit.caption") as mock_caption, \
             patch("streamlit.info") as mock_info:

            render_header({"available": True, "model_available": True, "message": "Ollama ready"}, {"available": True, "message": "Qdrant ready"})
            render_pipeline_bar(rerank_enabled=False)
            render_kpi_bar(record, rerank_enabled=False)
            render_answer_section(record, reconciled)
            render_evidence_explorer(record, show_previews=True)
            render_retrieval_inspector(record, rerank_enabled=False, top_k=10)
            render_performance_panel(record, rerank_enabled=False)

            assert mock_md.called
            assert mock_metric.called

    def test_render_components_abstained_record(self):
        budget = ContextBudgetInfo()
        citation_summary = CitationSummary()
        record = GroundedAnswerRecord(
            question="What is FlashAttention-3 SRAM?",
            answer="INSUFFICIENT_EVIDENCE",
            raw_response="INSUFFICIENT_EVIDENCE",
            abstained=True,
            refusal_reason="INSUFFICIENT_EVIDENCE",
            retrieved_chunks=[],
            context_budget=budget,
            citation_summary=citation_summary,
            retrieval_latency=0.05,
            rerank_latency=0.0,
            generation_latency=0.3,
            total_latency=0.35
        )

        with patch("streamlit.markdown") as mock_md:
            render_answer_section(record, [])
            assert mock_md.called
            # Ensure abstention box was rendered
            call_args = [str(call) for call in mock_md.call_args_list]
            assert any("ABSTENTION TRIGGERED" in arg for arg in call_args)


class TestAppModuleImports:
    """Confirms app.py imports properly and exposes main."""

    def test_app_imports_cleanly(self):
        import app
        assert hasattr(app, "main")
        assert hasattr(app, "get_cached_generator")
        assert hasattr(app, "BENCHMARK_EXAMPLES")
        assert len(app.BENCHMARK_EXAMPLES) >= 4

