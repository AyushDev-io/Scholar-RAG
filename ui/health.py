"""Health check utilities for ScholarRAG local services (Ollama, Qdrant, BM25)."""
import os
from pathlib import Path
from typing import Any, Dict
import requests

from configs.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def check_ollama_status(
    base_url: str = "http://localhost:11434",
    model_name: str = "qwen2.5:3b",
    timeout: float = 2.0
) -> Dict[str, Any]:
    """
    Checks if local Ollama daemon is reachable and whether the target model is loaded.
    Never raises uncaught exceptions.
    """
    settings = get_settings()
    url = getattr(settings.llm, "base_url", base_url)
    target_model = getattr(settings.llm, "model_name", model_name)

    try:
        resp = requests.get(f"{url.rstrip('/')}/api/tags", timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", [])]
            # Match name with or without tag (e.g. qwen2.5:3b or qwen2.5:3b-instruct)
            model_found = any(target_model in m for m in models)
            return {
                "available": True,
                "model_available": model_found,
                "model_name": target_model,
                "models_installed": models,
                "message": f"Ollama online ({target_model} {'ready' if model_found else 'missing'})"
            }
        return {
            "available": False,
            "model_available": False,
            "model_name": target_model,
            "models_installed": [],
            "message": f"Ollama HTTP {resp.status_code}"
        }
    except Exception as e:
        return {
            "available": False,
            "model_available": False,
            "model_name": target_model,
            "models_installed": [],
            "message": "Ollama service offline"
        }


def check_qdrant_status() -> Dict[str, Any]:
    """
    Checks if local Qdrant on-disk vector store exists and contains points.
    Reuses the shared singleton client from QdrantVectorStore to avoid Windows file locks.
    Never raises uncaught exceptions.
    """
    settings = get_settings()
    qdrant_path = getattr(settings.storage, "qdrant_path", "storage/qdrant")
    collection_name = getattr(settings.storage, "collection_name", "scholarrag_chunks")

    full_path = PROJECT_ROOT / qdrant_path
    if not full_path.exists():
        return {
            "available": False,
            "points_count": 0,
            "collection_name": collection_name,
            "message": f"Qdrant directory missing at {qdrant_path}"
        }

    try:
        from retrieval.vector_store import QdrantVectorStore
        store = QdrantVectorStore(storage_path=full_path, collection_name=collection_name)
        info = store.get_collection_info()
        points = info.get("points_count", 0)
        return {
            "available": True,
            "points_count": points,
            "collection_name": collection_name,
            "message": f"Qdrant online ({points} chunks indexed)"
        }
    except Exception as e:
        return {
            "available": False,
            "points_count": 0,
            "collection_name": collection_name,
            "message": f"Qdrant collection error: {str(e)[:60]}"
        }


def check_bm25_status() -> Dict[str, Any]:
    """Checks if pre-built BM25 sparse index exists on disk."""
    bm25_path = PROJECT_ROOT / "storage" / "bm25" / "bm25_corpus.pkl"
    available = bm25_path.exists()
    return {
        "available": available,
        "path": str(bm25_path),
        "message": "BM25 index ready" if available else "BM25 corpus file missing"
    }
