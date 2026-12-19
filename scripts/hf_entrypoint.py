"""Container entrypoint for Hugging Face Spaces / single-service public deployment."""
import os
import sys
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import get_settings
from configs.logger import setup_logger

logger = setup_logger("hf_entrypoint")


def _has_qdrant_data(qdrant_dir: Path) -> bool:
    if not qdrant_dir.exists():
        return False
    return any(p.name != ".gitkeep" for p in qdrant_dir.iterdir())


def _bootstrap_from_hf_dataset() -> None:
    dataset_repo = os.getenv("SCHOLARRAG_HF_DATASET_REPO", "").strip()
    if not dataset_repo:
        return

    settings = get_settings()
    qdrant_dir = settings.storage.get_qdrant_path()
    metadata_path = settings.arxiv.get_metadata_path()

    if _has_qdrant_data(qdrant_dir) and metadata_path.exists():
        logger.info("Corpus metadata and Qdrant store already present; skipping dataset bootstrap.")
        return

    logger.info(f"Bootstrapping ScholarRAG corpus from HF dataset '{dataset_repo}'...")
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=dataset_repo,
            repo_type="dataset",
            local_dir=str(PROJECT_ROOT),
            allow_patterns=[
                "data/metadata/papers_metadata.jsonl",
                "storage/qdrant/**",
            ],
            token=os.getenv("HF_TOKEN") or None,
        )
        logger.info("Dataset bootstrap completed.")
    except Exception as exc:
        logger.error(f"Dataset bootstrap failed: {exc}", exc_info=True)


def main() -> None:
    _bootstrap_from_hf_dataset()
    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("api.server:app", host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
