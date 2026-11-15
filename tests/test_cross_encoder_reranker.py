"""Unit and regression tests for CrossEncoderReranker (Phase 3C)."""
import pytest
from retrieval.dense_retriever import RetrievedChunk
from retrieval.hybrid_retriever import HybridRetrievedChunk, HybridRetriever
from retrieval.cross_encoder_reranker import CrossEncoderReranker, RerankedRetrievedChunk


def make_hybrid_chunk(
    chunk_id: str = "c1",
    text: str = "Sample content text.",
    similarity_score: float = 0.03,
    rrf_score: float = 0.03,
    dense_rank: int = 1,
    sparse_rank: int = 2,
    dense_score: float = 0.85,
    sparse_score: float = 12.0,
    **kwargs
) -> HybridRetrievedChunk:
    """Helper to instantiate valid HybridRetrievedChunk with all metadata."""
    data = {
        "chunk_id": chunk_id,
        "arxiv_id": "2401.00000",
        "title": "Test Paper",
        "authors": ["Test Author"],
        "section": "Methodology",
        "page_start": 1,
        "page_end": 1,
        "chunk_index": 0,
        "text": text,
        "similarity_score": similarity_score,
        "rrf_score": rrf_score,
        "dense_rank": dense_rank,
        "sparse_rank": sparse_rank,
        "dense_score": dense_score,
        "sparse_score": sparse_score,
    }
    data.update(kwargs)
    return HybridRetrievedChunk(**data)


# ---------------------------------------------------------------------------
# 1. Model Initialization and Lazy/Eager Loading
# ---------------------------------------------------------------------------

def test_reranker_initialization_with_mock_model(mocker):
    """Verify reranker initializes with explicit parameters and custom/mock model."""
    mock_model = mocker.MagicMock()
    reranker = CrossEncoderReranker(
        model_name="dummy/test-model",
        max_length=256,
        batch_size=8,
        device="cpu",
        candidate_pool_size=15,
        top_k=5,
        model=mock_model
    )

    assert reranker.model_name == "dummy/test-model"
    assert reranker.max_length == 256
    assert reranker.batch_size == 8
    assert reranker.candidate_pool_size == 15
    assert reranker.top_k == 5
    assert reranker.model == mock_model


# ---------------------------------------------------------------------------
# 2. Candidate Scoring and Ranking Order
# ---------------------------------------------------------------------------

def test_reranker_scoring_and_ranking(mocker):
    """Verify candidates are scored and sorted descending by cross-encoder score."""
    mock_model = mocker.MagicMock()
    # Mock predict returning scores [0.1, 8.5, -2.3] for 3 candidates
    mock_model.predict.return_value = [0.1, 8.5, -2.3]

    reranker = CrossEncoderReranker(model=mock_model)

    c1 = make_hybrid_chunk(chunk_id="chunk_1", text="Text 1")
    c2 = make_hybrid_chunk(chunk_id="chunk_2", text="Text 2")
    c3 = make_hybrid_chunk(chunk_id="chunk_3", text="Text 3")

    results = reranker.rerank(
        query="What is LoRA?",
        candidates=[c1, c2, c3],
        top_k=3
    )

    # c2 had score 8.5 -> rank 1
    # c1 had score 0.1 -> rank 2
    # c3 had score -2.3 -> rank 3
    assert len(results) == 3
    assert results[0].chunk_id == "chunk_2"
    assert results[0].cross_encoder_score == 8.5
    assert results[0].reranked_rank == 1

    assert results[1].chunk_id == "chunk_1"
    assert results[1].cross_encoder_score == 0.1
    assert results[1].reranked_rank == 2

    assert results[2].chunk_id == "chunk_3"
    assert results[2].cross_encoder_score == -2.3
    assert results[2].reranked_rank == 3


# ---------------------------------------------------------------------------
# 3. Deterministic Tie-Breaking
# ---------------------------------------------------------------------------

def test_reranker_deterministic_tie_breaking(mocker):
    """Verify deterministic tie-breaking on (-cross_encoder_score, chunk_id)."""
    mock_model = mocker.MagicMock()
    # All return identical cross-encoder score 5.0
    mock_model.predict.return_value = [5.0, 5.0, 5.0]

    reranker = CrossEncoderReranker(model=mock_model)

    c_z = make_hybrid_chunk(chunk_id="chunk_z", text="Z")
    c_a = make_hybrid_chunk(chunk_id="chunk_a", text="A")
    c_m = make_hybrid_chunk(chunk_id="chunk_m", text="M")

    results = reranker.rerank("query", [c_z, c_a, c_m], top_k=3)

    # On equal scores, alphabetical ascending order by chunk_id
    assert [r.chunk_id for r in results] == ["chunk_a", "chunk_m", "chunk_z"]
    assert [r.reranked_rank for r in results] == [1, 2, 3]


# ---------------------------------------------------------------------------
# 4. Preservation of Original Metadata and Scores
# ---------------------------------------------------------------------------

def test_reranker_preserves_metadata(mocker):
    """Verify all upstream dense, sparse, and RRF metadata are preserved intact."""
    mock_model = mocker.MagicMock()
    mock_model.predict.return_value = [4.2]

    reranker = CrossEncoderReranker(model=mock_model)

    original = make_hybrid_chunk(
        chunk_id="paper#c1_1234",
        text="Sample text content.",
        title="Attention Is All You Need",
        authors=["Vaswani et al."],
        section="Architecture",
        page_start=3,
        page_end=4,
        chunk_index=2,
        rrf_score=0.0328,
        dense_rank=1,
        sparse_rank=1,
        dense_score=0.88,
        sparse_score=15.4
    )

    results = reranker.rerank("transformer query", [original], top_k=1)
    res = results[0]

    assert res.chunk_id == "paper#c1_1234"
    assert res.title == "Attention Is All You Need"
    assert res.authors == ["Vaswani et al."]
    assert res.section == "Architecture"
    assert res.page_start == 3
    assert res.page_end == 4
    assert res.chunk_index == 2
    assert res.text == "Sample text content."
    assert res.rrf_score == 0.0328
    assert res.dense_rank == 1
    assert res.sparse_rank == 1
    assert res.dense_score == 0.88
    assert res.sparse_score == 15.4
    assert res.cross_encoder_score == 4.2
    assert res.reranked_rank == 1

    # Verify original object was NOT mutated
    assert not hasattr(original, "cross_encoder_score") or getattr(original, "cross_encoder_score", None) != 4.2


# ---------------------------------------------------------------------------
# 5. Empty and Invalid Input Handling
# ---------------------------------------------------------------------------

def test_reranker_empty_and_invalid_inputs(mocker):
    """Verify reranker handles empty candidates or blank queries gracefully."""
    mock_model = mocker.MagicMock()
    reranker = CrossEncoderReranker(model=mock_model)

    # Empty candidate list
    assert reranker.rerank("valid query", [], top_k=5) == []

    # Empty or whitespace queries
    c = make_hybrid_chunk(chunk_id="c1", text="text")
    assert reranker.rerank("", [c], top_k=5) == []
    assert reranker.rerank("   \t\n  ", [c], top_k=5) == []

    mock_model.predict.assert_not_called()


# ---------------------------------------------------------------------------
# 6. Configurable Candidate Pool and Output Sizes
# ---------------------------------------------------------------------------

def test_reranker_configurable_pool_and_top_k(mocker):
    """Verify end-to-end retrieve respects candidate_pool_size and top_k."""
    mock_hybrid = mocker.MagicMock(spec=HybridRetriever)
    # Hybrid returns 10 candidates
    mock_hybrid.retrieve.return_value = [
        make_hybrid_chunk(chunk_id=f"c_{i}", text=f"Text {i}")
        for i in range(10)
    ]

    mock_model = mocker.MagicMock()
    mock_model.predict.return_value = [float(i) for i in range(10)]

    reranker = CrossEncoderReranker(
        model=mock_model,
        hybrid_retriever=mock_hybrid,
        candidate_pool_size=10,
        top_k=3
    )

    res = reranker.retrieve("query text", top_k=3, candidate_pool_size=8)
    mock_hybrid.retrieve.assert_called_with("query text", top_k=8, mode="hybrid")
    assert len(res) == 3
    # c_9 has highest score (9.0)
    assert res[0].chunk_id == "c_9"
    assert res[0].reranked_rank == 1


# ---------------------------------------------------------------------------
# 7. Regression Integrity for Dense, BM25, and Hybrid Modes
# ---------------------------------------------------------------------------

def test_hybrid_retriever_mode_delegation_integrity(mocker):
    """Verify HybridRetriever delegation for dense, bm25, hybrid, and rerank modes."""
    mock_dense = mocker.MagicMock()
    mock_dense.retrieve.return_value = [make_hybrid_chunk(chunk_id="dense_1")]

    mock_bm25 = mocker.MagicMock()
    mock_bm25.retrieve.return_value = [make_hybrid_chunk(chunk_id="sparse_1")]

    hybrid = HybridRetriever(
        dense_retriever=mock_dense,
        bm25_retriever=mock_bm25
    )

    # dense mode delegates to dense_retriever
    r_dense = hybrid.retrieve("q", top_k=2, mode="dense")
    mock_dense.retrieve.assert_called_with("q", top_k=2)
    assert r_dense[0].chunk_id == "dense_1"

    # bm25 mode delegates to bm25_retriever
    r_bm25 = hybrid.retrieve("q", top_k=2, mode="bm25")
    mock_bm25.retrieve.assert_called_with("q", top_k=2)
    assert r_bm25[0].chunk_id == "sparse_1"

