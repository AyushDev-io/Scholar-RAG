export type ThemeMode = "dark" | "light";

export type AppRoute =
  | "home"
  | "answer"
  | "inspector"
  | "library"
  | "overview"
  | "settings";

export type QueryStageId =
  | "understanding_question"
  | "retrieving_research"
  | "preparing_evidence"
  | "generating_response"
  | "validating_citations";

export interface OllamaStatus {
  available: boolean;
  model_available: boolean;
  model_name: string;
  models_installed: string[];
  message: string;
}

export interface QdrantStatus {
  available: boolean;
  points_count: number;
  collection_name: string;
  message: string;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  ollama: OllamaStatus;
  qdrant: QdrantStatus;
}

export interface QuerySettingsConfig {
  top_k: number;
  enable_rerank: boolean;
  max_context_tokens: number;
}

export interface QueryRequest extends QuerySettingsConfig {
  question: string;
  auto_expand?: boolean;
}

export interface PipelineChunkItem {
  rank: number;
  doc_index: number | null;
  chunk_id: string;
  arxiv_id: string;
  title: string;
  authors: string[];
  section: string;
  page_start: number;
  page_end: number;
  chunk_index: number;
  text: string;
  score: number;
  rrf_score: number | null;
  dense_rank: number | null;
  sparse_rank: number | null;
  dense_score: number | null;
  sparse_score: number | null;
  cross_encoder_score: number | null;
  reranked_rank: number | null;
}

export interface ContextBudgetInfo {
  total_candidate_chunks: number;
  included_chunks_count: number;
  omitted_chunks_count: number;
  estimated_context_tokens: number;
  max_context_tokens: number;
  included_chunk_ids: string[];
  omitted_chunk_ids: string[];
}

export interface CitationRecord {
  raw_citation: string;
  doc_index: number | null;
  chunk_id: string | null;
  paper_title: string | null;
  claim_text: string | null;
  level1_valid: boolean;
  level1_failure_reason: string | null;
  level2_evaluated: boolean;
  level2_token_overlap_ratio: number;
  level2_shared_terms_count: number;
  level2_lexically_relevant: boolean;
  level3_status: string;
  level3_entailed: boolean | null;
}

export interface CitationSummary {
  total_citations: number;
  valid_citations_count: number;
  invalid_citations_count: number;
  citation_validity_rate: number;
  citation_precision: number;
  unsupported_claims_count: number;
  level2_lexical_relevance_rate: number;
  level3_status: string;
  citations: CitationRecord[];
}

export type ReconciledStatus =
  | "VALID_ALIGNED"
  | "RECONCILED_SWAP"
  | "INDEX_ONLY"
  | "CHUNK_MISMATCH"
  | "UNRESOLVED";

export interface ReconciledCitation {
  raw_citation: string;
  emitted_doc_index: number | null;
  emitted_chunk_id: string | null;
  actual_doc_index: number | null;
  actual_chunk_id: string | null;
  status: ReconciledStatus;
  reconciled_tag: string;
  is_reconciled: boolean;
  explanation: string;
}

export interface PipelineInspection {
  rrf_k: number;
  rerank_enabled: boolean;
  top_k: number;
  max_context_tokens: number;
  auto_expanded?: boolean;
  effective_top_k?: number | null;
  effective_max_context_tokens?: number | null;
  dense_model: string;
  sparse_algorithm: string;
  reranker_model: string | null;
  llm_model: string;
  dense_candidates: PipelineChunkItem[];
  sparse_candidates: PipelineChunkItem[];
  rrf_candidates: PipelineChunkItem[];
  reranked_candidates: PipelineChunkItem[];
}

export interface QueryLatencies {
  retrieval_s: number;
  rerank_s: number;
  generation_s: number;
  total_s: number;
  dense_ms: number;
  sparse_ms: number;
  rrf_ms: number;
}

export interface QueryResponse {
  question: string;
  answer: string;
  raw_response: string;
  abstained: boolean;
  refusal_reason: string | null;
  retrieved_chunks: PipelineChunkItem[];
  context_budget: ContextBudgetInfo;
  citation_summary: CitationSummary;
  reconciled_citations: ReconciledCitation[];
  latencies: QueryLatencies;
  pipeline: PipelineInspection;
}

export interface RecentQueryEntry {
  id: string;
  question: string;
  timestamp: string;
  abstained: boolean;
  response: QueryResponse;
}

export interface PaperRecord {
  arxiv_id: string;
  version: string;
  title: string;
  authors: string[];
  abstract: string;
  categories: string[];
  primary_category: string;
  published_date: string;
  pdf_url: string;
  doi: string | null;
  ingestion_status: string;
  indexed_chunks: number | null;
  non_reference_chunks: number | null;
}

export interface CorpusStats {
  total_papers: number;
  total_chunks: number | null;
  non_reference_chunks: number | null;
  qdrant_available: boolean;
}

export interface PapersResponse {
  corpus_stats: CorpusStats;
  papers: PaperRecord[];
}

export interface SuggestedQuestion {
  question_id: string;
  question_type: string;
  difficulty: string;
  topic: string;
  question: string;
}

export interface RetrievalConfigMetrics {
  config_name: string;
  strategy: string;
  query_instruction_enabled: boolean;
  ce_candidate_pool: number | null;
  output_top_k: number;
  recall_at_5: number;
  recall_at_10: number;
  complete_at_5: number;
  complete_at_10: number;
  mrr: number;
  ndcg_at_10: number;
  latency_p50_ms: number;
  latency_mean_ms: number;
}

export interface OverviewResponse {
  benchmark_name: string;
  corpus_papers: number;
  corpus_chunks: number;
  total_questions: number;
  composition: {
    single_hop: number;
    multi_chunk: number;
    unanswerable: number;
  };
  retrieval_highlight: {
    config_name: string;
    evaluated_questions: number;
    recall_at_10: number;
    mrr: number;
    complete_evidence_set_at_10: number;
    ndcg_at_10: number;
    p50_latency_ms: number;
  };
  generation_highlight: {
    model: string;
    evaluated_questions: number;
    substantive_answers: number;
    abstentions: number;
    unanswerable_abstention_rate: number;
    level1_citation_validity_rate: number;
    valid_citations_count: number;
    total_citations_emitted: number;
    mean_generation_s: number;
    p50_generation_s: number;
    level3_status: string;
  };
  retrieval_configs_count: number;
  retrieval_configs: RetrievalConfigMetrics[];
  suggested_questions: SuggestedQuestion[];
}

export interface SettingsResponse {
  llm: {
    provider: string;
    model: string;
    temperature: number;
    max_tokens: number;
    context_window: number;
    timeout_seconds: number;
  };
  embedding: {
    provider?: string;
    model_name: string;
    dimension: number;
    device: string;
  };
  reranker: {
    available?: boolean;
    model_name: string;
    candidate_pool_size: number;
    top_k: number;
    device: string;
  };
  storage: {
    qdrant_path: string;
    collection_name: string;
    exclude_sections: string[];
  };
  defaults: QuerySettingsConfig;
}

export interface ApiErrorPayload {
  code: string;
  message: string;
  detail?: string | null;
}
