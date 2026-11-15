"""Unit and regression tests for BM25 Sparse Retrieval and Hybrid RRF Fusion."""
import pytest
from retrieval.bm25_retriever import BM25Retriever, tokenize_scientific_text
from retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion, rrf_fuse


def make_chunk(
    chunk_id: str = "c1",
    similarity_score: float = 0.5,
    section: str = "Methodology",
    text: str = "Sample content text.",
    **kwargs
) -> RetrievedChunk:
    """Helper to instantiate valid RetrievedChunk instances with minimal required boilerplate."""
    data = {
        "chunk_id": chunk_id,
        "arxiv_id": "2401.00000",
        "title": "Test Paper",
        "authors": ["Test Author"],
        "section": section,
        "page_start": 1,
        "page_end": 1,
        "chunk_index": 0,
        "text": text,
        "similarity_score": similarity_score,
    }
    data.update(kwargs)
    return RetrievedChunk(**data)


# ---------------------------------------------------------------------------
# 1. Scientific Tokenization Tests
# ---------------------------------------------------------------------------

def test_tokenize_scientific_text_acronyms_and_symbols():
    """Verify scientific tokenization preserves hyphens, dots, carets, and alphanumeric terms."""
    text = "TorchCurves, Qwen2.5-Coder, BGE-base-en-v1.5 and R^2 metric with LoRA C2-routing."
    tokens = tokenize_scientific_text(text)
    
    assert "torchcurves" in tokens
    assert "qwen2.5-coder" in tokens
    assert "bge-base-en-v1.5" in tokens
    assert "r^2" in tokens
    assert "lora" in tokens
    assert "c2-routing" in tokens
    # Common stopwords removed
    assert "and" not in tokens
    assert "with" not in tokens


def test_tokenize_scientific_text_empty_and_noise():
    """Verify empty string or punctuation-only strings return empty lists."""
    assert tokenize_scientific_text("") == []
    assert tokenize_scientific_text("   ... ??? !!! --- ") == []


# ---------------------------------------------------------------------------
# 2. BM25 Index Construction and Scoring Tests
# ---------------------------------------------------------------------------

def test_bm25_index_and_scoring():
    """Verify BM25 index builds from corpus and ranks relevant documents highest."""
    chunks = [
        {"chunk_id": "c1", "text": "Low-rank adaptation LoRA freezes pre-trained model weights.", "section": "Methodology", "payload": {}},
        {"chunk_id": "c2", "text": "Convolutional networks are applied to computer vision tasks.", "section": "Introduction", "payload": {}},
        {"chunk_id": "c3", "text": "LoRA decomposes weight updates into low-rank matrices A and B.", "section": "Methodology", "payload": {}},
    ]
    bm25 = BM25Retriever(build_on_init=False)
    bm25.build_from_chunks(chunks)

    assert len(bm25.chunk_ids) == 3
    results = bm25.retrieve("What is low-rank adaptation LoRA?", top_k=2)
    assert len(results) == 2
    # c1 and c3 should be the top hits as they discuss LoRA
    top_ids = [r.chunk_id for r in results]
    assert "c1" in top_ids or "c3" in top_ids
    assert "c2" not in top_ids
    assert results[0].bm25_score > 0.0


def test_bm25_section_filtering():
    """Verify that References sections are filtered out during indexing or retrieval."""
    chunks = [
        {"chunk_id": "c_ref", "text": "Low-rank adaptation LoRA citations and bibliography.", "section": "References", "payload": {}},
        {"chunk_id": "c_valid", "text": "Low-rank adaptation LoRA parameter efficient fine-tuning.", "section": "Abstract", "payload": {}},
    ]
    bm25 = BM25Retriever(exclude_sections=["References"], build_on_init=False)
    bm25.build_from_chunks(chunks)

    # c_ref should be excluded
    assert len(bm25.chunk_ids) == 1
    assert bm25.chunk_ids[0] == "c_valid"

    res = bm25.retrieve("LoRA", top_k=5)
    assert len(res) == 1
    assert res[0].chunk_id == "c_valid"


def test_bm25_empty_query():
    """Verify that an empty or whitespace query returns an empty result list without errors."""
    bm25 = BM25Retriever(build_on_init=False)
    bm25.build_from_chunks([{"chunk_id": "c1", "text": "Test passage", "section": "Intro", "payload": {}}])
    assert bm25.retrieve("", top_k=5) == []
    assert bm25.retrieve("   ", top_k=5) == []


# ---------------------------------------------------------------------------
# 3. RRF Fusion and Hybrid Search Tests
# ---------------------------------------------------------------------------

def test_rrf_fuse_logic():
    """Verify RRF formula sum(1 / (k + rank)) and score accumulation."""
    dense = [
        make_chunk(chunk_id="A", similarity_score=0.9),
        make_chunk(chunk_id="B", similarity_score=0.8),
    ]
    sparse = [
        make_chunk(chunk_id="B", similarity_score=15.0),
        make_chunk(chunk_id="C", similarity_score=10.0),
    ]

    # k=60
    # A: dense rank 1 (1/61)
    # B: dense rank 2 (1/62) + sparse rank 1 (1/61) = 1/62 + 1/61
    # C: sparse rank 2 (1/62)
    fused = rrf_fuse(dense, sparse, rrf_k=60, top_k=3)
    assert len(fused) == 3
    # B should be #1 because it appears in both lists
    assert fused[0].chunk_id == "B"
    expected_b_score = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
    assert abs(fused[0].rrf_score - expected_b_score) < 1e-6
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1

    # A should be #2 (1/61 > 1/62)
    assert fused[1].chunk_id == "A"
    assert fused[1].dense_rank == 1
    assert fused[1].sparse_rank is None

    # C should be #3
    assert fused[2].chunk_id == "C"
    assert fused[2].dense_rank is None
    assert fused[2].sparse_rank == 2


def test_rrf_deterministic_tie_breaking():
    """Verify deterministic tie-breaking on (score, chunk_id)."""
    # Item X rank 1 in sparse only: 1/(60+1)
    # Item Y rank 1 in dense only: 1/(60+1)
    dense_list = [make_chunk(chunk_id="Y_id", similarity_score=0.9)]
    sparse_list = [make_chunk(chunk_id="X_id", similarity_score=10.0)]

    fused = rrf_fuse(dense_list, sparse_list, rrf_k=60, top_k=2)
    # Both have rrf_score = 1/61. By tie-breaker (-rrf_score, chunk_id), 'X_id' < 'Y_id'
    assert fused[0].chunk_id == "X_id"
    assert fused[1].chunk_id == "Y_id"


def test_hybrid_retriever_modes_and_parameters(mocker):
    """Verify HybridRetriever executes correct branch for 'dense', 'bm25', and 'hybrid'."""
    mock_dense = mocker.MagicMock(spec=DenseRetriever)
    mock_dense.retrieve.return_value = [
        make_chunk(chunk_id="d1", similarity_score=0.85, section="Intro")
    ]
    mock_bm25 = mocker.MagicMock(spec=BM25Retriever)
    mock_bm25.retrieve.return_value = [
        make_chunk(chunk_id="s1", similarity_score=12.5, section="Intro")
    ]

    retriever = HybridRetriever(
        dense_retriever=mock_dense,
        bm25_retriever=mock_bm25,
        rrf_k=60,
        dense_candidates=15,
        sparse_candidates=15,
        top_k=5
    )

    # Test mode="dense"
    res_dense = retriever.retrieve("query text", mode="dense", top_k=3)
    mock_dense.retrieve.assert_called_with("query text", top_k=3)
    assert len(res_dense) == 1
    assert res_dense[0].chunk_id == "d1"

    # Test mode="bm25"
    res_bm25 = retriever.retrieve("query text", mode="bm25", top_k=4)
    mock_bm25.retrieve.assert_called_with("query text", top_k=4)
    assert len(res_bm25) == 1
    assert res_bm25[0].chunk_id == "s1"

    # Test mode="hybrid"
    res_hybrid = retriever.retrieve("query text", mode="hybrid", top_k=5)
    mock_dense.retrieve.assert_called_with("query text", top_k=15)
    mock_bm25.retrieve.assert_called_with("query text", top_k=15)
    assert len(res_hybrid) == 2


# ---------------------------------------------------------------------------
# 4. Dense Retriever Regression Integrity Test
# ---------------------------------------------------------------------------

def test_dense_retriever_regression_integrity(mocker):
    """Verify DenseRetriever behavior, interfaces, and default exclusions remain unchanged."""
    mock_vector_store = mocker.MagicMock()
    mock_vector_store.search.return_value = [
        {
            "point_id": "uuid1",
            "score": 0.88,
            "payload": {
                "chunk_id": "paper1#c1_1234",
                "arxiv_id": "paper1",
                "title": "Sample Paper",
                "authors": ["Author A"],
                "section": "Methods",
                "page_start": 2,
                "page_end": 2,
                "chunk_index": 1,
                "text": "Methods description text."
            }
        }
    ]
    mock_embedder = mocker.MagicMock()
    mock_embedder.embed_query.return_value = [0.05] * 768

    retriever = DenseRetriever(
        embedder=mock_embedder,
        vector_store=mock_vector_store,
        top_k=5
    )

    results = retriever.retrieve("test regression query")
    assert len(results) == 1
    r = results[0]
    assert r.chunk_id == "paper1#c1_1234"
    assert r.similarity_score == 0.88
    assert r.section == "Methods"
    # Exclusion must default to ["References"]
    _, kwargs = mock_vector_store.search.call_args
    assert kwargs.get("exclude_sections") == ["References"]
