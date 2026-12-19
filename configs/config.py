"""Configuration models and loader using Pydantic Settings and PyYAML."""
from pathlib import Path
from typing import List, Optional
import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ArxivConfig(BaseModel):
    categories: List[str] = Field(default_factory=lambda: ["cs.LG", "cs.CL"])
    default_limit: int = 2000
    pilot_limit: int = 30
    batch_page_size: int = 50
    request_delay_seconds: float = 3.0
    max_retries: int = 5
    backoff_factor: float = 2.0
    metadata_path: str = "data/metadata/papers_metadata.jsonl"
    checkpoint_path: str = "data/metadata/download_checkpoint.json"

    def get_metadata_path(self) -> Path:
        return PROJECT_ROOT / self.metadata_path

    def get_checkpoint_path(self) -> Path:
        return PROJECT_ROOT / self.checkpoint_path


class StorageConfig(BaseModel):
    raw_pdf_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    metadata_dir: str = "data/metadata"
    qdrant_path: str = "storage/qdrant"
    collection_name: str = "scholar_papers"

    def get_raw_pdf_dir(self) -> Path:
        p = PROJECT_ROOT / self.raw_pdf_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_processed_dir(self) -> Path:
        p = PROJECT_ROOT / self.processed_dir
        p.mkdir(parents=True, exist_ok=True)
        return p

    def get_qdrant_path(self) -> Path:
        p = PROJECT_ROOT / self.qdrant_path
        p.mkdir(parents=True, exist_ok=True)
        return p


class EmbeddingConfig(BaseModel):
    provider: str = "local"  # "local" | "cloudflare"
    model_name: str = "BAAI/bge-base-en-v1.5"
    cf_model: str = "@cf/baai/bge-base-en-v1.5"
    account_id: Optional[str] = None
    api_token: Optional[str] = None
    dimension: int = 768
    batch_size: int = 32
    normalize_embeddings: bool = True
    device: str = "cpu"
    query_instruction: str = ""


class ChunkingConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 64
    min_chunk_length: int = 50


class RetrievalConfig(BaseModel):
    top_k: int = 5
    similarity_threshold: float = 0.0
    exclude_sections: List[str] = Field(default_factory=lambda: ["References"])


class RerankerConfig(BaseModel):
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    candidate_pool_size: int = 20
    top_k: int = 10
    max_length: int = 512
    batch_size: int = 16
    device: str = "cpu"


class LLMConfig(BaseModel):
    provider: str = "ollama"
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:3b"
    api_key: Optional[str] = None
    temperature: float = 0.1
    max_tokens: int = 1024
    context_window: int = 4096
    timeout_seconds: int = 60


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_dir: str = "logs"
    log_file: str = "logs/scholar_rag.log"

    def get_log_file(self) -> Path:
        p = PROJECT_ROOT / self.log_file
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


class Settings(BaseSettings):
    arxiv: ArxivConfig = Field(default_factory=ArxivConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @classmethod
    def load_from_yaml(cls, yaml_path: Optional[Path] = None) -> "Settings":
        if yaml_path is None:
            yaml_path = PROJECT_ROOT / "configs" / "settings.yaml"

        if yaml_path.exists():
            with open(yaml_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            env_overrides = cls()
            for section_name in env_overrides.model_fields_set:
                section_val = getattr(env_overrides, section_name)
                if isinstance(section_val, BaseModel) and isinstance(data.get(section_name), dict):
                    for field_name in section_val.model_fields_set:
                        data[section_name][field_name] = getattr(section_val, field_name)
                elif isinstance(section_val, BaseModel) and section_name not in data:
                    data[section_name] = section_val.model_dump()
            return cls(**data)
        return cls()


_settings_instance: Optional[Settings] = None


def get_settings(yaml_path: Optional[Path] = None, reload: bool = False) -> Settings:
    global _settings_instance
    if _settings_instance is None or reload:
        _settings_instance = Settings.load_from_yaml(yaml_path)
    return _settings_instance

