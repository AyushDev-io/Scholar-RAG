"""Unit tests for dense retrieval filtering and BGE query instruction configurations."""
import pytest
from configs.config import get_settings
from retrieval.dense_retriever import DenseRetriever
from retrieval.embedder import BGEEmbedder


def test_references_section_exclusion_by_default(mocker):
    """Verify that References section chunks are excluded by default in retrieval search."""
    mock_vector_store = mocker.MagicMock()
    mock_vector_store.search.return_value = []
    mock_embedder = mocker.MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 768

    retriever = DenseRetriever(
        embedder=mock_embedder,
        vector_store=mock_vector_store
    )

    retriever.retrieve("What is retrieval augmented generation?", top_k=5)

    # Verify vector_store.search was called with exclude_sections=["References"]
    mock_vector_store.search.assert_called_once()
    _, kwargs = mock_vector_store.search.call_args
    assert kwargs.get("exclude_sections") == ["References"]


def test_configurable_section_exclusion(mocker):
    """Verify that section exclusion can be overridden (e.g. to empty list or custom sections)."""
    mock_vector_store = mocker.MagicMock()
    mock_vector_store.search.return_value = []
    mock_embedder = mocker.MagicMock()
    mock_embedder.embed_query.return_value = [0.1] * 768

    retriever = DenseRetriever(
        embedder=mock_embedder,
        vector_store=mock_vector_store,
        exclude_sections=[]
    )

    retriever.retrieve("Query without exclusions", top_k=5)
    _, kwargs = mock_vector_store.search.call_args
    assert kwargs.get("exclude_sections") == []


def test_bge_query_instruction_configuration(mocker):
    """Verify BGE query instruction is applied ONLY to queries and not documents."""
    import numpy as np
    mock_st_model = mocker.MagicMock()
    mock_st_model.encode.return_value = np.array([0.1] * 768)
    mocker.patch("retrieval.embedder.SentenceTransformer", return_value=mock_st_model)

    instruction = "Represent this sentence for searching relevant passages: "

    # 1. With instruction
    embedder_with_inst = BGEEmbedder(query_instruction=instruction)
    embedder_with_inst.embed_query("Sample question")
    mock_st_model.encode.assert_called_with(
        f"{instruction}Sample question",
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # 2. Document encoding must NEVER prepend query instruction
    mock_st_model.reset_mock()
    embedder_with_inst.embed_texts(["Document passage 1", "Document passage 2"])
    # The first positional arg to encode must be raw texts
    args, _ = mock_st_model.encode.call_args
    assert args[0] == ["Document passage 1", "Document passage 2"]

    # 3. Without instruction (default baseline)
    mock_st_model.reset_mock()
    embedder_default = BGEEmbedder(query_instruction="")
    embedder_default.embed_query("Sample question")
    mock_st_model.encode.assert_called_with(
        "Sample question",
        normalize_embeddings=True,
        convert_to_numpy=True
    )

