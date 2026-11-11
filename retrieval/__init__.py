"""Retrieval components: embedding generation, vector storage, and dense retrieval."""
from .embedder import BGEEmbedder, get_embedder
from .vector_store import QdrantVectorStore, VectorStoreInterface
from .dense_retriever import DenseRetriever, RetrievedChunk

__all__ = [
    "BGEEmbedder",
    "get_embedder",
    "QdrantVectorStore",
    "VectorStoreInterface",
    "DenseRetriever",
    "RetrievedChunk",
]

