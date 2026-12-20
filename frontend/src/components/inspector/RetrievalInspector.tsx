import { useMemo, useState } from "react";
import {
  ArrowLeft,
  ChevronDown,
  ChevronRight,
  Cpu,
  Database,
  FileText,
  Filter,
  GitMerge,
  Layers,
  Search,
  SlidersHorizontal,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn, formatPaperTitle } from "@/lib/utils";
import type { PipelineChunkItem, QueryResponse } from "@/types/api";

type InspectorStage = "dense" | "sparse" | "rrf" | "rerank" | "context";

interface RetrievalInspectorProps {
  queryResult: QueryResponse | null;
  onBackToAnswer: () => void;
  onGoHome: () => void;
  onFocusChunkInEvidence: (chunkId: string) => void;
}

export function RetrievalInspector({
  queryResult,
  onBackToAnswer,
  onGoHome,
  onFocusChunkInEvidence,
}: RetrievalInspectorProps) {
  const [activeStage, setActiveStage] = useState<InspectorStage>("rrf");
  const [filterText, setFilterText] = useState("");
  const [expandedKeys, setExpandedKeys] = useState<Record<string, boolean>>({});

  const toggleExpand = (key: string) => {
    setExpandedKeys((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const activeItems = useMemo(() => {
    if (!queryResult) return [];
    const { pipeline } = queryResult;
    const raw =
      activeStage === "dense"
        ? pipeline.dense_candidates
        : activeStage === "sparse"
          ? pipeline.sparse_candidates
          : activeStage === "rrf"
            ? pipeline.rrf_candidates
            : activeStage === "rerank"
              ? pipeline.reranked_candidates
              : queryResult.retrieved_chunks;

    const q = filterText.trim().toLowerCase();
    if (!q) return raw;
    return raw.filter(
      (item) =>
        item.title.toLowerCase().includes(q) ||
        item.arxiv_id.toLowerCase().includes(q) ||
        item.chunk_id.toLowerCase().includes(q) ||
        item.section.toLowerCase().includes(q) ||
        item.text.toLowerCase().includes(q)
    );
  }, [activeStage, filterText, queryResult]);

  if (!queryResult) {
    return (
      <Card>
        <CardContent className="p-8 text-center space-y-3">
          <div className="mx-auto flex h-10 w-10 items-center justify-center rounded-xl bg-[var(--surface-elevated)] text-[var(--accent)]">
            <SlidersHorizontal className="h-5 w-5" />
          </div>
          <h2 className="text-base font-semibold text-[var(--text-primary)]">
            No retrieval trace loaded
          </h2>
          <p className="mx-auto max-w-md text-sm text-[var(--text-secondary)]">
            Run a research query first to inspect the live Dense (BGE), Sparse (BM25), Hybrid RRF,
            optional Cross-Encoder, and Context Budget pipeline stages.
          </p>
          <Button onClick={onGoHome} size="sm">
            Start a research query
          </Button>
        </CardContent>
      </Card>
    );
  }

  const { pipeline, context_budget, latencies } = queryResult;
  const includedIds = new Set(context_budget.included_chunk_ids);
  const omittedIds = new Set(context_budget.omitted_chunk_ids);

  const stages: {
    id: InspectorStage;
    step: string;
    title: string;
    subtitle: string;
    count: number | string;
    latency: string;
    icon: React.ComponentType<{ className?: string }>;
  }[] = [
    {
      id: "dense",
      step: "1",
      title: "Dense Retrieval",
      subtitle: pipeline.dense_model,
      count: `${pipeline.dense_candidates.length} hits`,
      latency: `${latencies.dense_ms.toFixed(1)} ms`,
      icon: Database,
    },
    {
      id: "sparse",
      step: "2",
      title: "Sparse Retrieval",
      subtitle: pipeline.sparse_algorithm,
      count: `${pipeline.sparse_candidates.length} hits`,
      latency: `${latencies.sparse_ms.toFixed(1)} ms`,
      icon: Search,
    },
    {
      id: "rrf",
      step: "3",
      title: "Hybrid Fusion (RRF)",
      subtitle: `k = ${pipeline.rrf_k}`,
      count: `${pipeline.rrf_candidates.length} fused`,
      latency: `${latencies.rrf_ms.toFixed(1)} ms`,
      icon: GitMerge,
    },
    {
      id: "rerank",
      step: "4",
      title: "Cross-Encoder",
      subtitle: pipeline.rerank_enabled
        ? pipeline.reranker_model || "Enabled"
        : "Disabled (default)",
      count: pipeline.rerank_enabled ? `${pipeline.reranked_candidates.length} ranked` : "Skipped",
      latency: pipeline.rerank_enabled ? `${(latencies.rerank_s * 1000).toFixed(0)} ms` : "0 ms",
      icon: Cpu,
    },
    {
      id: "context",
      step: "5",
      title: "Final Context",
      subtitle: `${context_budget.estimated_context_tokens}/${context_budget.max_context_tokens} tok`,
      count: `${context_budget.included_chunks_count} in`,
      latency: `${context_budget.omitted_chunks_count} omitted`,
      icon: Layers,
    },
  ];

  const budgetPct = Math.min(
    100,
    Math.round(
      (context_budget.estimated_context_tokens / Math.max(1, context_budget.max_context_tokens)) *
        100
    )
  );

  return (
    <div className="space-y-5 pb-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="space-y-1 min-w-0">
          <div className="flex items-center gap-2">
            <Button variant="ghost" size="sm" onClick={onBackToAnswer} className="-ml-2">
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to answer
            </Button>
          </div>
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
            Retrieval Pipeline Inspector
          </h1>
          <p className="text-xs text-[var(--text-secondary)] truncate max-w-2xl">
            Query: “{queryResult.question}”
          </p>
        </div>

        <div className="flex items-center gap-2 font-mono text-xs text-[var(--text-secondary)]">
          <Badge variant="neutral">Top-K: {pipeline.top_k}</Badge>
          <Badge variant="neutral">
            Total retrieval: {(latencies.retrieval_s * 1000).toFixed(1)} ms
          </Badge>
        </div>
      </div>

      {/* 5-Stage Interactive Pipeline Selector */}
      <div className="grid gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
        {stages.map((st) => {
          const Icon = st.icon;
          const isActive = activeStage === st.id;
          return (
            <button
              key={st.id}
              type="button"
              onClick={() => setActiveStage(st.id)}
              className={cn(
                "flex flex-col justify-between gap-2 rounded-xl border p-3 text-left transition-colors cursor-pointer",
                isActive
                  ? "border-[var(--accent)] bg-[var(--accent-soft)]/70"
                  : "border-[var(--border)] bg-[var(--surface)] hover:border-[var(--accent)]/50"
              )}
            >
              <div className="flex items-center justify-between gap-1.5">
                <span className="font-mono text-[10px] font-semibold text-[var(--accent)]">
                  STAGE {st.step}
                </span>
                <Icon className="h-3.5 w-3.5 text-[var(--text-secondary)]" />
              </div>
              <div>
                <div className="text-xs font-semibold text-[var(--text-primary)]">{st.title}</div>
                <div className="mt-0.5 truncate font-mono text-[10px] text-[var(--text-secondary)]">
                  {st.subtitle}
                </div>
              </div>
              <div className="flex items-center justify-between border-t border-[var(--border)]/60 pt-1.5 font-mono text-[10px] text-[var(--text-secondary)]">
                <span>{st.count}</span>
                <span>{st.latency}</span>
              </div>
            </button>
          );
        })}
      </div>

      {/* Stage Explanation & Controls */}
      <Card>
        <CardHeader className="pb-3 border-b border-[var(--border)]/70">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="space-y-0.5">
              <CardTitle>
                {activeStage === "dense" && "Stage 1: Dense Retrieval (BGE Embeddings)"}
                {activeStage === "sparse" && "Stage 2: Sparse Retrieval (BM25Okapi)"}
                {activeStage === "rrf" &&
                  `Stage 3: Hybrid Fusion (Reciprocal Rank Fusion, k=${pipeline.rrf_k})`}
                {activeStage === "rerank" && "Stage 4: Optional Cross-Encoder Reranking"}
                {activeStage === "context" && "Stage 5: Final Context Supplied to Generator"}
              </CardTitle>
              <p className="text-xs text-[var(--text-secondary)]">
                {activeStage === "dense" &&
                  "Cosine similarity search over 768-d BAAI/bge-base-en-v1.5 embeddings in Qdrant (References excluded)."}
                {activeStage === "sparse" &&
                  "In-memory BM25Okapi lexical scoring with scientific tokenization (unbounded BM25 scores, References excluded)."}
                {activeStage === "rrf" &&
                  "Combines dense and sparse candidate pools via 1 / (60 + rank) without uncalibrated score mixing."}
                {activeStage === "rerank" &&
                  (pipeline.rerank_enabled
                    ? `Joint query-chunk scoring using ${pipeline.reranker_model} (unbounded logit scores).`
                    : "Cross-encoder reranking was disabled for this query; Hybrid RRF top-K fed directly to the context budgeter.")}
                {activeStage === "context" &&
                  `Chunks packed into the ${context_budget.max_context_tokens.toLocaleString()}-token prompt budget (~4 chars/token heuristic) as [Doc i | ID: ...].`}
              </p>
            </div>

            <div className="relative w-full sm:w-64">
              <Filter className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[var(--text-secondary)]" />
              <input
                type="text"
                value={filterText}
                onChange={(e) => setFilterText(e.target.value)}
                placeholder="Filter by title, arXiv ID, chunk..."
                className="h-8 w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] pl-8 pr-3 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-secondary)] focus:border-[var(--accent)] focus:outline-none"
              />
            </div>
          </div>

          {activeStage === "context" && (
            <div className="mt-3 space-y-1.5">
              <div className="flex items-center justify-between font-mono text-[11px] text-[var(--text-secondary)]">
                <span>
                  Token Budget Usage: {context_budget.estimated_context_tokens.toLocaleString()} /{" "}
                  {context_budget.max_context_tokens.toLocaleString()} tokens ({budgetPct}%)
                </span>
                <span>
                  Included: {context_budget.included_chunks_count} · Omitted:{" "}
                  {context_budget.omitted_chunks_count}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--surface-elevated)]">
                <div
                  className="h-full rounded-full bg-[var(--accent)] transition-all"
                  style={{ width: `${budgetPct}%` }}
                />
              </div>
              {context_budget.omitted_chunk_ids.length > 0 && (
                <div className="font-mono text-[11px] text-[var(--status-warning)]">
                  Omitted due to budget ceiling: {context_budget.omitted_chunk_ids.join(", ")}
                </div>
              )}
            </div>
          )}
        </CardHeader>

        <CardContent className="pt-4 space-y-2.5">
          {activeStage === "rerank" && !pipeline.rerank_enabled ? (
            <div className="rounded-lg border border-dashed border-[var(--border)] bg-[var(--bg)]/40 p-6 text-center space-y-1.5">
              <div className="text-sm font-medium text-[var(--text-primary)]">
                Cross-Encoder Reranking Disabled
              </div>
              <p className="text-xs text-[var(--text-secondary)] max-w-md mx-auto">
                Hybrid RRF is enabled by default for sub-200ms CPU retrieval. Enable the{" "}
                <span className="font-medium text-[var(--text-primary)]">
                  Cross-Encoder Reranker
                </span>{" "}
                toggle in Settings and re-run a query to inspect{" "}
                <span className="font-mono">ms-marco-MiniLM-L-6-v2</span> logits here.
              </p>
            </div>
          ) : activeItems.length === 0 ? (
            <div className="py-6 text-center text-xs text-[var(--text-secondary)]">
              No chunks match the current filter.
            </div>
          ) : (
            activeItems.map((item) => {
              const expandKey = `${activeStage}:${item.chunk_id}`;
              const isExpanded = Boolean(expandedKeys[expandKey]);
              const isIncludedInContext = includedIds.has(item.chunk_id);
              const isOmitted = omittedIds.has(item.chunk_id);

              return (
                <StageResultCard
                  key={expandKey}
                  stage={activeStage}
                  item={item}
                  expanded={isExpanded}
                  onToggle={() => toggleExpand(expandKey)}
                  inContext={isIncludedInContext}
                  omitted={isOmitted}
                  onFocusEvidence={
                    isIncludedInContext ? () => onFocusChunkInEvidence(item.chunk_id) : undefined
                  }
                />
              );
            })
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function StageResultCard({
  stage,
  item,
  expanded,
  onToggle,
  inContext,
  omitted,
  onFocusEvidence,
}: {
  stage: InspectorStage;
  item: PipelineChunkItem;
  expanded: boolean;
  onToggle: () => void;
  inContext: boolean;
  omitted: boolean;
  onFocusEvidence?: () => void;
}) {
  const scoreBadge = (() => {
    if (stage === "dense") return `Cosine ${item.score.toFixed(4)}`;
    if (stage === "sparse") return `BM25 ${item.score.toFixed(2)}`;
    if (stage === "rerank") {
      return `CE Logit ${(item.cross_encoder_score ?? item.score).toFixed(4)}`;
    }
    if (stage === "context" && item.cross_encoder_score !== null) {
      return `CE ${item.cross_encoder_score.toFixed(4)}`;
    }
    return `RRF ${(item.rrf_score ?? item.score).toFixed(4)}`;
  })();

  return (
    <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 transition-colors">
      <button
        type="button"
        onClick={onToggle}
        aria-expanded={expanded}
        className="flex w-full items-start justify-between gap-3 p-3 text-left hover:bg-[var(--surface-elevated)]/40 cursor-pointer"
      >
        <div className="flex items-start gap-2.5 min-w-0">
          <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-[var(--border)] bg-[var(--surface)] font-mono text-[11px] font-semibold text-[var(--text-primary)]">
            {stage === "context" && item.doc_index ? `D${item.doc_index}` : `#${item.rank}`}
          </span>
          <div className="min-w-0">
            <div className="text-xs font-medium text-[var(--text-primary)] truncate">
              {formatPaperTitle(item.title)}
            </div>
            <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
              <span>{item.chunk_id}</span>
              <span>·</span>
              <span>{item.section}</span>
              <span>·</span>
              <span>
                pp. {item.page_start}-{item.page_end}
              </span>
            </div>
          </div>
        </div>

        <div className="flex shrink-0 items-center gap-1.5">
          {inContext && stage !== "context" && (
            <Badge variant="success" className="text-[10px]">
              In context
            </Badge>
          )}
          {omitted && (
            <Badge variant="warning" className="text-[10px]">
              Omitted
            </Badge>
          )}
          <Badge variant="accent" className="font-mono text-[10px]">
            {scoreBadge}
          </Badge>
          {expanded ? (
            <ChevronDown className="h-4 w-4 text-[var(--text-secondary)]" />
          ) : (
            <ChevronRight className="h-4 w-4 text-[var(--text-secondary)]" />
          )}
        </div>
      </button>

      {expanded && (
        <div className="border-t border-[var(--border)]/70 p-3 space-y-2.5">
          {/* Available modality rank & score trace */}
          <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-[var(--text-secondary)]">
            {item.dense_rank !== null && (
              <span className="rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5">
                Dense Rank #{item.dense_rank} (score {item.dense_score?.toFixed(4) ?? "—"})
              </span>
            )}
            {item.sparse_rank !== null && (
              <span className="rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5">
                BM25 Rank #{item.sparse_rank} (score {item.sparse_score?.toFixed(2) ?? "—"})
              </span>
            )}
            {item.rrf_score !== null && (
              <span className="rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5">
                RRF {item.rrf_score.toFixed(6)}
              </span>
            )}
            {item.reranked_rank !== null && (
              <span className="rounded border border-[var(--border)] bg-[var(--surface)] px-2 py-0.5">
                CE Rank #{item.reranked_rank} ({item.cross_encoder_score?.toFixed(4) ?? "—"})
              </span>
            )}
          </div>

          <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-3 text-xs leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap">
            {item.text}
          </div>

          {onFocusEvidence && (
            <div className="flex justify-end">
              <Button variant="outline" size="sm" onClick={onFocusEvidence}>
                <FileText className="h-3.5 w-3.5" />
                Highlight in Evidence Panel
              </Button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
