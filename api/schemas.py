"""Pydantic request and response schemas for the ScholarRAG HTTP API bridge."""
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from generation.citation_validator import CitationSummary
from generation.grounded_answer_generator import ContextBudgetInfo
from scripts.query import ReconciledCitation


class OllamaStatusResponse(BaseModel):
    available: bool
    model_available: bool
    model_name: str
    models_installed: List[str] = Field(default_factory=list)
    message: str


class QdrantStatusResponse(BaseModel):
    available: bool
    points_count: int = 0
    collection_name: str
    message: str


class HealthResponse(BaseModel):
    status: str  # "ok" | "degraded"
    ollama: OllamaStatusResponse
    qdrant: QdrantStatusResponse


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=10, ge=3, le=20)
    enable_rerank: bool = False
    max_context_tokens: int = Field(default=3200, ge=1200, le=4800)
    auto_expand: bool = True


class PipelineChunkItem(BaseModel):
    rank: int
    doc_index: Optional[int] = None
    chunk_id: str
    arxiv_id: str
    title: str
    authors: List[str] = Field(default_factory=list)
    section: str
    page_start: int
    page_end: int
    chunk_index: int
    text: str
    score: float
    rrf_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    cross_encoder_score: Optional[float] = None
    reranked_rank: Optional[int] = None


class PipelineInspection(BaseModel):
    rrf_k: int = 60
    rerank_enabled: bool = False
    top_k: int = 10
    max_context_tokens: int = 3200
    auto_expanded: bool = False
    effective_top_k: Optional[int] = None
    effective_max_context_tokens: Optional[int] = None
    dense_model: str
    sparse_algorithm: str = "BM25Okapi"
    reranker_model: Optional[str] = None
    llm_model: str
    dense_candidates: List[PipelineChunkItem] = Field(default_factory=list)
    sparse_candidates: List[PipelineChunkItem] = Field(default_factory=list)
    rrf_candidates: List[PipelineChunkItem] = Field(default_factory=list)
    reranked_candidates: List[PipelineChunkItem] = Field(default_factory=list)


class QueryLatencies(BaseModel):
    retrieval_s: float = 0.0
    rerank_s: float = 0.0
    generation_s: float = 0.0
    total_s: float = 0.0
    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    rrf_ms: float = 0.0


class QueryResponse(BaseModel):
    question: str
    answer: str
    raw_response: str
    abstained: bool
    refusal_reason: Optional[str] = None
    retrieved_chunks: List[PipelineChunkItem] = Field(default_factory=list)
    context_budget: ContextBudgetInfo
    citation_summary: CitationSummary
    reconciled_citations: List[ReconciledCitation] = Field(default_factory=list)
    latencies: QueryLatencies
    pipeline: PipelineInspection


class PaperRecord(BaseModel):
    arxiv_id: str
    version: str
    title: str
    authors: List[str] = Field(default_factory=list)
    abstract: str
    categories: List[str] = Field(default_factory=list)
    primary_category: str
    published_date: str
    pdf_url: str
    doi: Optional[str] = None
    ingestion_status: str
    indexed_chunks: Optional[int] = None
    non_reference_chunks: Optional[int] = None


class CorpusStats(BaseModel):
    total_papers: int
    total_chunks: Optional[int] = None
    non_reference_chunks: Optional[int] = None
    qdrant_available: bool


class PapersResponse(BaseModel):
    corpus_stats: CorpusStats
    papers: List[PaperRecord] = Field(default_factory=list)


class SuggestedQuestion(BaseModel):
    question_id: str
    question_type: str
    difficulty: str
    topic: str
    question: str


class RetrievalConfigMetrics(BaseModel):
    config_name: str
    strategy: str
    query_instruction_enabled: bool
    ce_candidate_pool: Optional[int] = None
    output_top_k: int
    recall_at_5: float
    recall_at_10: float
    complete_at_5: float
    complete_at_10: float
    mrr: float
    ndcg_at_10: float
    latency_p50_ms: float
    latency_mean_ms: float


class OverviewResponse(BaseModel):
    benchmark_name: str
    corpus_papers: int
    corpus_chunks: int
    total_questions: int
    composition: Dict[str, int]
    retrieval_highlight: Dict[str, Any]
    generation_highlight: Dict[str, Any]
    retrieval_configs_count: int
    retrieval_configs: List[RetrievalConfigMetrics] = Field(default_factory=list)
    suggested_questions: List[SuggestedQuestion] = Field(default_factory=list)


class SettingsResponse(BaseModel):
    llm: Dict[str, Any]
    embedding: Dict[str, Any]
    reranker: Dict[str, Any]
    storage: Dict[str, Any]
    defaults: Dict[str, Any]


class ApiErrorResponse(BaseModel):
    code: str
    message: str
    detail: Optional[str] = None
