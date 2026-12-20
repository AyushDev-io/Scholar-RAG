"""Unit and API tests for ScholarRAG Starlette HTTP bridge."""
from unittest.mock import MagicMock, patch

from starlette.testclient import TestClient

from api.schemas import HealthResponse, OllamaStatusResponse, QdrantStatusResponse
from api.server import app
from generation.citation_validator import CitationRecord, CitationSummary
from generation.grounded_answer_generator import ContextBudgetInfo, GroundedAnswerRecord
from retrieval.dense_retriever import RetrievedChunk
from retrieval.hybrid_retriever import HybridRetrievedChunk


client = TestClient(app)


def _sample_chunk(chunk_id: str = "2611.14397#c1_be58ee527444f3a2") -> HybridRetrievedChunk:
    return HybridRetrievedChunk(
        chunk_id=chunk_id,
        arxiv_id="2611.14397",
        title="A Margin Perspective on LoRA",
        authors=["Author One"],
        section="Abstract",
        page_start=1,
        page_end=1,
        chunk_index=1,
        text="LoRA reduces trainable parameters during fine-tuning.",
        similarity_score=0.0328,
        rrf_score=0.0328,
        dense_rank=1,
        sparse_rank=1,
        dense_score=0.84,
        sparse_score=24.1,
    )


class TestHealthAndMetadataEndpoints:
    def test_health_endpoint_ok(self):
        with patch(
            "api.server.check_ollama_status",
            return_value=OllamaStatusResponse(
                available=True,
                model_available=True,
                model_name="qwen2.5:3b",
                models_installed=["qwen2.5:3b"],
                message="Ollama online (qwen2.5:3b ready)",
            ),
        ), patch(
            "api.server.check_qdrant_status",
            return_value=QdrantStatusResponse(
                available=True,
                points_count=1924,
                collection_name="scholar_papers",
                message="Qdrant online (1,924 chunks indexed)",
            ),
        ):
            resp = client.get("/api/health")
            assert resp.status_code == 200
            data = resp.json()
            assert data["status"] == "ok"
            assert data["ollama"]["model_available"] is True
            assert data["qdrant"]["points_count"] == 1924

    def test_settings_endpoint_returns_yaml_defaults(self):
        resp = client.get("/api/settings")
        assert resp.status_code == 200
        data = resp.json()
        assert data["llm"]["model"] == "qwen2.5:3b"
        assert data["embedding"]["model_name"] == "BAAI/bge-base-en-v1.5"
        assert data["defaults"]["top_k"] == 10
        assert data["defaults"]["max_context_tokens"] == 3200
        assert data["defaults"]["enable_rerank"] is False

    def test_papers_endpoint_reads_30_paper_corpus(self):
        with patch("api.server._scroll_qdrant_chunk_counts", return_value=(True, {"2611.14516": {"total": 40, "non_ref": 32}})):
            resp = client.get("/api/papers")
            assert resp.status_code == 200
            data = resp.json()
            assert data["corpus_stats"]["total_papers"] == 30
            assert len(data["papers"]) == 30
            first = data["papers"][0]
            assert first["arxiv_id"] == "2611.14516"
            assert first["indexed_chunks"] == 40
            assert first["non_reference_chunks"] == 32

    def test_overview_endpoint_returns_verified_benchmark_metrics(self):
        with patch("api.server._scroll_qdrant_chunk_counts", return_value=(True, {"2611.14516": {"total": 1924, "non_ref": 1331}})):
            resp = client.get("/api/overview")
            assert resp.status_code == 200
            data = resp.json()
            assert data["total_questions"] == 75
            assert data["composition"] == {"single_hop": 30, "multi_chunk": 20, "unanswerable": 25}
            assert data["retrieval_configs_count"] == 16
            assert data["retrieval_highlight"]["recall_at_10"] == 0.91
            assert data["retrieval_highlight"]["mrr"] == 0.7473
            assert data["retrieval_highlight"]["complete_evidence_set_at_10"] == 0.84
            assert data["generation_highlight"]["level1_citation_validity_rate"] == 0.9189
            assert len(data["suggested_questions"]) == 4


class TestQueryEndpoints:
    def test_query_validation_rejects_blank_question(self):
        resp = client.post("/api/query", json={"question": "   "})
        assert resp.status_code == 400
        assert resp.json()["code"] == "validation_error"

    def test_query_returns_503_when_ollama_offline(self):
        degraded = HealthResponse(
            status="degraded",
            ollama=OllamaStatusResponse(
                available=False,
                model_available=False,
                model_name="qwen2.5:3b",
                models_installed=[],
                message="Ollama service offline",
            ),
            qdrant=QdrantStatusResponse(
                available=True,
                points_count=1924,
                collection_name="scholar_papers",
                message="Qdrant online",
            ),
        )
        with patch("api.server.get_health_status", return_value=degraded):
            resp = client.post("/api/query", json={"question": "What is LoRA?"})
            assert resp.status_code == 503
            assert resp.json()["code"] == "ollama_offline"

    def test_query_executes_pipeline_and_reconciles_citations(self):
        ok_health = HealthResponse(
            status="ok",
            ollama=OllamaStatusResponse(
                available=True,
                model_available=True,
                model_name="qwen2.5:3b",
                models_installed=["qwen2.5:3b"],
                message="Ollama online",
            ),
            qdrant=QdrantStatusResponse(
                available=True,
                points_count=1924,
                collection_name="scholar_papers",
                message="Qdrant online",
            ),
        )
        chunk = _sample_chunk()
        fake_record = GroundedAnswerRecord(
            question="What is LoRA?",
            answer="LoRA reduces trainable parameters [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2].",
            raw_response="LoRA reduces trainable parameters [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2].",
            abstained=False,
            retrieved_chunks=[chunk],
            context_budget=ContextBudgetInfo(
                total_candidate_chunks=1,
                included_chunks_count=1,
                omitted_chunks_count=0,
                estimated_context_tokens=120,
                max_context_tokens=3200,
                included_chunk_ids=[chunk.chunk_id],
            ),
            citation_summary=CitationSummary(
                total_citations=1,
                valid_citations_count=1,
                invalid_citations_count=0,
                citation_validity_rate=1.0,
                citation_precision=1.0,
                level2_lexical_relevance_rate=1.0,
                citations=[
                    CitationRecord(
                        raw_citation="[Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]",
                        doc_index=1,
                        chunk_id=chunk.chunk_id,
                        paper_title=chunk.title,
                        level1_valid=True,
                        level2_evaluated=True,
                        level2_token_overlap_ratio=0.5,
                        level2_lexically_relevant=True,
                    )
                ],
            ),
            retrieval_latency=0.12,
            rerank_latency=0.0,
            generation_latency=4.2,
            total_latency=4.32,
        )

        mock_retriever = MagicMock()
        mock_retriever.rrf_k = 60
        mock_retriever.dense_candidates = 20
        mock_retriever.sparse_candidates = 20
        mock_retriever.top_k = 10
        mock_retriever.dense_retriever.retrieve.return_value = [
            RetrievedChunk.from_chunk(chunk, similarity_score=0.84)
        ]
        mock_retriever.bm25_retriever.retrieve.return_value = [
            RetrievedChunk.from_chunk(chunk, similarity_score=24.1)
        ]

        with patch("api.server.get_health_status", return_value=ok_health), patch(
            "api.server.get_hybrid_retriever", return_value=mock_retriever
        ), patch("api.server.OllamaProvider"), patch(
            "api.server.GroundedAnswerGenerator.answer_question", return_value=fake_record
        ):
            resp = client.post("/api/query", json={"question": "What is LoRA?", "top_k": 10})
            assert resp.status_code == 200
            data = resp.json()
            assert data["abstained"] is False
            assert len(data["retrieved_chunks"]) == 1
            assert data["reconciled_citations"][0]["status"] == "VALID_ALIGNED"
            assert data["pipeline"]["rrf_k"] == 60

    def test_query_stream_emits_stages_and_result(self):
        ok_health = HealthResponse(
            status="ok",
            ollama=OllamaStatusResponse(
                available=True,
                model_available=True,
                model_name="qwen2.5:3b",
                models_installed=["qwen2.5:3b"],
                message="Ollama online",
            ),
            qdrant=QdrantStatusResponse(
                available=True,
                points_count=1924,
                collection_name="scholar_papers",
                message="Qdrant online",
            ),
        )
        chunk = _sample_chunk()
        mock_retriever = MagicMock()
        mock_retriever.rrf_k = 60
        mock_retriever.dense_candidates = 20
        mock_retriever.sparse_candidates = 20
        mock_retriever.top_k = 10
        mock_retriever.dense_retriever.retrieve.return_value = [chunk]
        mock_retriever.bm25_retriever.retrieve.return_value = [chunk]

        fake_llm = MagicMock()
        fake_llm.timeout_seconds = 180
        fake_llm.base_url = "http://localhost:11434"
        fake_llm.generate.return_value = MagicMock(
            content="LoRA is parameter-efficient [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2]."
        )

        with patch("api.server.get_health_status", return_value=ok_health), patch(
            "api.server.get_hybrid_retriever", return_value=mock_retriever
        ), patch("api.server.OllamaProvider", return_value=fake_llm):
            with client.stream("POST", "/api/query/stream", json={"question": "What is LoRA?"}) as stream:
                body = "".join(stream.iter_text())
                assert "event: stage" in body
                assert "understanding_question" in body
                assert "retrieving_research" in body
                assert "generating_response" in body
                assert "validating_citations" in body
                assert "event: result" in body


class TestPublicDeploymentProtections:
    def test_security_headers_and_sanitized_settings(self):
        resp = client.get("/api/settings")
        assert resp.status_code == 200
        assert resp.headers.get("x-content-type-options") == "nosniff"
        assert resp.headers.get("x-frame-options") == "DENY"
        assert resp.headers.get("referrer-policy") == "strict-origin-when-cross-origin"
        assert "base_url" not in resp.json()["llm"]

    def test_query_rejects_oversized_question(self):
        resp = client.post("/api/query", json={"question": "x" * 2001})
        assert resp.status_code == 422
        assert resp.json()["code"] == "validation_error"

    def test_debug_off_hides_internal_error_detail(self, monkeypatch):
        monkeypatch.delenv("SCHOLARRAG_DEBUG", raising=False)
        degraded = HealthResponse(
            status="degraded",
            ollama=OllamaStatusResponse(
                available=False,
                model_available=False,
                model_name="qwen2.5:3b",
                models_installed=[],
                message="Ollama offline internal detail",
            ),
            qdrant=QdrantStatusResponse(
                available=True,
                points_count=1924,
                collection_name="scholar_papers",
                message="Qdrant online",
            ),
        )
        with patch("api.server.get_health_status", return_value=degraded):
            resp = client.post("/api/query", json={"question": "What is LoRA?"})
            assert resp.status_code == 503
            assert resp.json()["detail"] is None

    def test_rate_limit_enforced_per_ip(self, monkeypatch):
        import api.server as srv

        monkeypatch.setenv("SCHOLARRAG_RATE_LIMIT_RPM", "2")
        srv._rate_limit_buckets.clear()
        try:
            r1 = client.post("/api/query", json={"question": "   "}, headers={"x-forwarded-for": "203.0.113.9"})
            r2 = client.post("/api/query", json={"question": "   "}, headers={"x-forwarded-for": "203.0.113.9"})
            r3 = client.post("/api/query", json={"question": "   "}, headers={"x-forwarded-for": "203.0.113.9"})
            assert r1.status_code == 400
            assert r2.status_code == 400
            assert r3.status_code == 429
            assert r3.json()["code"] == "rate_limited"
        finally:
            srv._rate_limit_buckets.clear()

    def test_spa_fallback_serves_built_frontend_when_present(self):
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert "ScholarRAG" in resp.text

    def test_adaptive_expansion_rescues_narrow_top_k_abstention(self):
        ok_health = HealthResponse(
            status="ok",
            ollama=OllamaStatusResponse(
                available=True,
                model_available=True,
                model_name="qwen2.5:3b",
                models_installed=["qwen2.5:3b"],
                message="Ollama online",
            ),
            qdrant=QdrantStatusResponse(
                available=True,
                points_count=1924,
                collection_name="scholar_papers",
                message="Qdrant online",
            ),
        )
        chunks = [_sample_chunk(chunk_id=f"2611.14469#c{i}_abcd") for i in range(12)]
        mock_retriever = MagicMock()
        mock_retriever.rrf_k = 60
        mock_retriever.dense_candidates = 20
        mock_retriever.sparse_candidates = 20
        mock_retriever.top_k = 5
        mock_retriever.dense_retriever.retrieve.return_value = [
            RetrievedChunk.from_chunk(c, similarity_score=0.8) for c in chunks
        ]
        mock_retriever.bm25_retriever.retrieve.return_value = [
            RetrievedChunk.from_chunk(c, similarity_score=10.0) for c in chunks
        ]

        fake_llm = MagicMock()
        fake_llm.timeout_seconds = 60
        fake_llm.generate.side_effect = [
            MagicMock(content="INSUFFICIENT_EVIDENCE", finish_reason="stop"),
            MagicMock(
                content="C2-Routing uses cropping and compression [Doc 6 | ID: 2611.14469#c5_abcd].",
                finish_reason="stop",
            ),
        ]

        with patch("api.server.get_health_status", return_value=ok_health), patch(
            "api.server.get_hybrid_retriever", return_value=mock_retriever
        ), patch("api.server.OllamaProvider", return_value=fake_llm):
            resp = client.post(
                "/api/query",
                json={"question": "How does C2-Routing work?", "top_k": 5, "max_context_tokens": 2400},
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["abstained"] is False
            assert "cropping and compression" in data["answer"]
            assert data["pipeline"]["auto_expanded"] is True
            assert data["pipeline"]["effective_top_k"] == 12
            assert fake_llm.generate.call_count == 2

    def test_slim_cloud_rerank_request_falls_back_to_hybrid_rrf(self):
        ok_health = HealthResponse(
            status="ok",
            ollama=OllamaStatusResponse(
                available=True,
                model_available=True,
                model_name="qwen2.5:3b",
                models_installed=["qwen2.5:3b"],
                message="Ollama online",
            ),
            qdrant=QdrantStatusResponse(
                available=True,
                points_count=1924,
                collection_name="scholar_papers",
                message="Qdrant online",
            ),
        )
        chunk = _sample_chunk()
        mock_retriever = MagicMock()
        mock_retriever.rrf_k = 60
        mock_retriever.dense_candidates = 20
        mock_retriever.sparse_candidates = 20
        mock_retriever.top_k = 10
        mock_retriever.dense_retriever.retrieve.return_value = [
            RetrievedChunk.from_chunk(chunk, similarity_score=0.84)
        ]
        mock_retriever.bm25_retriever.retrieve.return_value = [
            RetrievedChunk.from_chunk(chunk, similarity_score=24.1)
        ]
        fake_llm = MagicMock()
        fake_llm.timeout_seconds = 60
        fake_llm.generate.return_value = MagicMock(
            content="LoRA freezes base weights [Doc 1 | ID: 2611.14397#c1_be58ee527444f3a2].",
            finish_reason="stop",
        )

        with patch("api.server._is_reranker_supported", return_value=False):
            settings_resp = client.get("/api/settings")
            assert settings_resp.status_code == 200
            assert settings_resp.json()["reranker"]["available"] is False

            with patch("api.server.get_health_status", return_value=ok_health), patch(
                "api.server.get_hybrid_retriever", return_value=mock_retriever
            ), patch("api.server.OllamaProvider", return_value=fake_llm):
                query_resp = client.post(
                    "/api/query",
                    json={"question": "What is LoRA?", "enable_rerank": True},
                )
                assert query_resp.status_code == 200
                data = query_resp.json()
                assert data["pipeline"]["rerank_enabled"] is False
                assert "LoRA freezes base weights" in data["answer"]

    def test_conversational_greeting_returns_instant_guide(self):
        with patch("api.server.get_hybrid_retriever") as mock_ret:
            for msg in ("hi", "no", "what can you do?"):
                resp = client.post("/api/query", json={"question": msg})
                assert resp.status_code == 200
                data = resp.json()
                assert data["abstained"] is False
                assert "ScholarRAG" in data["answer"]
                assert data["retrieved_chunks"] == []
            mock_ret.assert_not_called()

    def test_upstream_rate_limit_surfaces_429_code(self):
        from generation.openai_compatible_provider import UpstreamLLMError

        ok_health = HealthResponse(
            status="ok",
            ollama=OllamaStatusResponse(
                available=True,
                model_available=True,
                model_name="openai/gpt-oss-20b",
                models_installed=["openai/gpt-oss-20b"],
                message="Groq online",
            ),
            qdrant=QdrantStatusResponse(
                available=True,
                points_count=1924,
                collection_name="scholar_papers",
                message="Qdrant online",
            ),
        )
        chunk = _sample_chunk()
        mock_retriever = MagicMock()
        mock_retriever.rrf_k = 60
        mock_retriever.dense_candidates = 20
        mock_retriever.sparse_candidates = 20
        mock_retriever.top_k = 10
        mock_retriever.dense_retriever.retrieve.return_value = [
            RetrievedChunk.from_chunk(chunk, similarity_score=0.84)
        ]
        mock_retriever.bm25_retriever.retrieve.return_value = [
            RetrievedChunk.from_chunk(chunk, similarity_score=24.1)
        ]
        failing_llm = MagicMock()
        failing_llm.timeout_seconds = 60
        failing_llm.generate.side_effect = UpstreamLLMError(
            "Groq rate limit reached.", status_code=429, code="rate_limited"
        )

        with patch("api.server.get_health_status", return_value=ok_health), patch(
            "api.server.get_hybrid_retriever", return_value=mock_retriever
        ), patch("api.server.OllamaProvider", return_value=failing_llm):
            resp = client.post("/api/query", json={"question": "What is LoRA?"})
            assert resp.status_code == 429
            assert resp.json()["code"] == "rate_limited"

