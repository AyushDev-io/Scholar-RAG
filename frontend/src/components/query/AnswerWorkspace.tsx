import { useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  FileText,
  RefreshCw,
  SlidersHorizontal,
  Sparkles,
  User,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { AbstentionBanner } from "@/components/query/AbstentionBanner";
import { CitationText } from "@/components/query/CitationText";
import { QueryComposer } from "@/components/query/QueryComposer";
import { StageProgress } from "@/components/query/StageProgress";
import type { QueryErrorState } from "@/hooks/useResearchSession";
import { cn, formatPaperTitle } from "@/lib/utils";
import type { QueryResponse, QuerySettingsConfig, QueryStageId } from "@/types/api";

interface AnswerWorkspaceProps {
  activeQuestion: string;
  result: QueryResponse | null;
  isLoading: boolean;
  currentStage: QueryStageId | null;
  completedStages: QueryStageId[];
  error: QueryErrorState | null;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
  onRetry: () => void;
  onOpenInspector: () => void;
  onOpenEvidenceDrawer?: () => void;
  followUpDraft: string;
  onFollowUpChange: (value: string) => void;
  onSubmitFollowUp: (question: string) => void;
  onCancel: () => void;
  settings: QuerySettingsConfig;
  onUpdateSettings: (patch: Partial<QuerySettingsConfig>) => void;
}

const ERROR_TITLE_BY_CODE: Record<string, string> = {
  ollama_offline: "LLM service unavailable",
  model_missing: "Configured LLM model unavailable",
  generation_timeout: "Generation request timed out",
  rate_limited: "LLM rate limit temporarily reached",
  qdrant_unavailable: "Qdrant vector store unavailable",
  retrieval_failure: "Retrieval pipeline error",
  backend_unreachable: "Python API server unreachable",
};

export function AnswerWorkspace({
  activeQuestion,
  result,
  isLoading,
  currentStage,
  completedStages,
  error,
  selectedChunkId,
  onSelectChunk,
  onRetry,
  onOpenInspector,
  onOpenEvidenceDrawer,
  followUpDraft,
  onFollowUpChange,
  onSubmitFollowUp,
  onCancel,
  settings,
  onUpdateSettings,
}: AnswerWorkspaceProps) {
  const [copied, setCopied] = useState(false);

  const handleCopyAnswer = async () => {
    if (!result?.answer) return;
    try {
      await navigator.clipboard.writeText(result.answer);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard API unavailable
    }
  };

  const swappedCount =
    result?.reconciled_citations.filter((c) => c.status === "RECONCILED_SWAP").length ?? 0;

  const isConversationalReply =
    Boolean(result) &&
    !result?.abstained &&
    (result?.retrieved_chunks.length ?? 0) === 0 &&
    (result?.citation_summary.total_citations ?? 0) === 0;

  const verificationBadge = (() => {
    if (!result || result.abstained) return null;
    if (isConversationalReply) {
      return { variant: "neutral" as const, label: "Assistant guide" };
    }
    const summary = result.citation_summary;
    if (summary.total_citations === 0) {
      return { variant: "warning" as const, label: "No citations emitted" };
    }
    if (summary.invalid_citations_count === 0) {
      return { variant: "success" as const, label: "Citations verified" };
    }
    if (swappedCount > 0 && summary.invalid_citations_count === swappedCount) {
      return { variant: "warning" as const, label: `${swappedCount} index swap reconciled` };
    }
    return {
      variant: "danger" as const,
      label: `${summary.invalid_citations_count} citation issue${
        summary.invalid_citations_count > 1 ? "s" : ""
      }`,
    };
  })();

  return (
    <div className="flex min-h-full flex-col justify-between gap-6 pb-4">
      <div className="space-y-5">
        {/* User Question */}
        {activeQuestion && (
          <div className="flex items-start gap-3 rounded-xl border border-[var(--border)] bg-[var(--surface)] px-4 py-3.5">
            <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-[var(--border)] bg-[var(--surface-elevated)] text-[var(--accent)]">
              <User className="h-3.5 w-3.5" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="text-[11px] font-medium text-[var(--text-secondary)]">
                Research question
              </div>
              <p className="mt-0.5 text-sm sm:text-base font-medium leading-snug text-[var(--text-primary)]">
                {activeQuestion}
              </p>
            </div>
          </div>
        )}

        {/* Loading Stage Progress */}
        {isLoading && (
          <StageProgress currentStage={currentStage} completedStages={completedStages} />
        )}

        {/* Error State */}
        {!isLoading && error && (
          <Card className="border-[var(--status-danger-border)] bg-[var(--status-danger-bg)]">
            <CardContent className="p-5 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2.5">
                  <AlertTriangle className="h-5 w-5 text-[var(--status-danger)]" />
                  <h3 className="text-sm font-semibold text-[var(--text-primary)]">
                    {ERROR_TITLE_BY_CODE[error.code] ?? "Query execution error"}
                  </h3>
                </div>
                <Badge variant="danger" className="font-mono text-[10px]">
                  {error.code}
                </Badge>
              </div>
              <p className="text-sm text-[var(--text-primary)]">{error.message}</p>
              {error.detail && (
                <pre className="overflow-x-auto rounded-lg border border-[var(--border)] bg-[var(--surface)] p-2.5 font-mono text-[11px] text-[var(--text-secondary)]">
                  {error.detail}
                </pre>
              )}
              <div className="pt-1">
                <Button variant="outline" size="sm" onClick={onRetry}>
                  <RefreshCw className="h-3.5 w-3.5" />
                  Retry query
                </Button>
              </div>
            </CardContent>
          </Card>
        )}

        {/* Result State */}
        {!isLoading && !error && result && (
          <>
            {result.abstained ? (
              <AbstentionBanner
                refusalReason={result.refusal_reason}
                candidateCount={result.retrieved_chunks.length}
                retrievalLatencyS={result.latencies.retrieval_s}
                totalLatencyS={result.latencies.total_s}
              />
            ) : (
              <Card>
                <CardHeader className="border-b border-[var(--border)]/70 pb-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Sparkles className="h-4 w-4 text-[var(--accent)]" />
                      <CardTitle className="text-base">Answer</CardTitle>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      {result.pipeline.auto_expanded && (
                        <Badge variant="accent" className="font-mono text-[10px]">
                          Auto-expanded to Top-
                          {result.pipeline.effective_top_k ?? result.retrieved_chunks.length}
                        </Badge>
                      )}
                      {verificationBadge && (
                        <Badge variant={verificationBadge.variant}>
                          <CheckCircle2 className="h-3 w-3" />
                          {verificationBadge.label}
                        </Badge>
                      )}
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={() => void handleCopyAnswer()}
                      >
                        {copied ? (
                          <>
                            <Check className="h-3.5 w-3.5 text-[var(--status-success)]" />
                            Copied
                          </>
                        ) : (
                          <>
                            <Copy className="h-3.5 w-3.5" />
                            Copy answer
                          </>
                        )}
                      </Button>
                    </div>
                  </div>
                </CardHeader>

                <CardContent className="pt-4 space-y-5">
                  <CitationText
                    text={result.answer}
                    citations={result.citation_summary.citations}
                    reconciled={result.reconciled_citations}
                    selectedChunkId={selectedChunkId}
                    onSelectChunk={onSelectChunk}
                  />

                  {/* Honest Verification & Runtime Telemetry Strip */}
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 px-3.5 py-2.5 font-mono text-[11px] text-[var(--text-secondary)]">
                    <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                      <span>
                        L1 Valid:{" "}
                        <strong className="text-[var(--text-primary)]">
                          {result.citation_summary.valid_citations_count}/
                          {result.citation_summary.total_citations}
                        </strong>
                      </span>
                      <span>
                        L2 Overlap:{" "}
                        <strong className="text-[var(--text-primary)]">
                          {(result.citation_summary.level2_lexical_relevance_rate * 100).toFixed(0)}%
                        </strong>
                      </span>
                      <span>L3 Entailment: {result.citation_summary.level3_status}</span>
                      <span>
                        Context: {result.context_budget.estimated_context_tokens}/
                        {result.context_budget.max_context_tokens} tok
                      </span>
                      <span>
                        Latency: {(result.latencies.retrieval_s * 1000).toFixed(0)}ms ret ·{" "}
                        {result.latencies.generation_s.toFixed(1)}s gen
                      </span>
                    </div>

                    <button
                      type="button"
                      onClick={onOpenInspector}
                      className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline cursor-pointer"
                    >
                      <SlidersHorizontal className="h-3 w-3" />
                      Inspect pipeline
                    </button>
                  </div>
                </CardContent>
              </Card>
            )}

            {/* Supporting Evidence Summary */}
            {!isConversationalReply && (
            <Card>
              <CardHeader className="pb-2">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <FileText className="h-4 w-4 text-[var(--accent)]" />
                    <CardTitle>
                      {result.abstained ? "Retrieved Candidate Passages" : "Supporting Evidence"}
                    </CardTitle>
                  </div>
                  <div className="flex items-center gap-2">
                    <Badge variant="neutral" className="font-mono text-[10px]">
                      {result.retrieved_chunks.length} source
                      {result.retrieved_chunks.length === 1 ? "" : "s"}
                    </Badge>
                    {onOpenEvidenceDrawer && result.retrieved_chunks.length > 0 && (
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        onClick={onOpenEvidenceDrawer}
                        className="xl:hidden h-7 px-2 text-[11px]"
                      >
                        Open drawer
                      </Button>
                    )}
                  </div>
                </div>
              </CardHeader>
              <CardContent className="space-y-2.5">
                {result.retrieved_chunks.length === 0 ? (
                  <p className="text-xs text-[var(--text-secondary)]">
                    No context passages were returned by retrieval.
                  </p>
                ) : (
                  result.retrieved_chunks.map((chunk) => {
                    const isSelected = selectedChunkId === chunk.chunk_id;
                    const citedMatch = result.reconciled_citations.some(
                      (rc) => rc.actual_chunk_id === chunk.chunk_id
                    );
                    return (
                      <button
                        key={chunk.chunk_id}
                        type="button"
                        onClick={() => onSelectChunk(chunk.chunk_id)}
                        className={cn(
                          "w-full rounded-lg border p-3 text-left transition-colors cursor-pointer",
                          isSelected
                            ? "border-[var(--accent)] bg-[var(--accent-soft)]/60"
                            : "border-[var(--border)] bg-[var(--bg)]/50 hover:border-[var(--accent)]/50"
                        )}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-start gap-2.5 min-w-0">
                            <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-[var(--accent)]/40 bg-[var(--accent-soft)] font-mono text-[10px] font-semibold text-[var(--accent)]">
                              {chunk.doc_index ?? chunk.rank}
                            </span>
                            <div className="min-w-0">
                              <div className="text-xs font-medium text-[var(--text-primary)] truncate">
                                {formatPaperTitle(chunk.title)}
                              </div>
                              <div className="mt-0.5 font-mono text-[10px] text-[var(--text-secondary)] truncate">
                                arXiv:{chunk.arxiv_id} · {chunk.chunk_id} · {chunk.section} (pp.{" "}
                                {chunk.page_start}-{chunk.page_end})
                              </div>
                            </div>
                          </div>

                          <div className="flex shrink-0 items-center gap-1.5">
                            {citedMatch && (
                              <Badge variant="success" className="text-[10px]">
                                Cited
                              </Badge>
                            )}
                            <Badge variant="neutral" className="font-mono text-[10px]">
                              {chunk.score.toFixed(4)}
                            </Badge>
                          </div>
                        </div>

                        <p className="mt-2 line-clamp-2 text-xs leading-relaxed text-[var(--text-secondary)]">
                          {chunk.text}
                        </p>
                      </button>
                    );
                  })
                )}
              </CardContent>
            </Card>
            )}
          </>
        )}

        {!isLoading && !error && !result && !activeQuestion && (
          <Card>
            <CardContent className="p-6 text-center text-sm text-[var(--text-secondary)]">
              Enter a research question below to run Hybrid RRF retrieval and grounded generation.
            </CardContent>
          </Card>
        )}
      </div>

      {/* Pinned Query Composer */}
      <div className="sticky bottom-0 bg-[var(--bg)]/90 pt-2 backdrop-blur-xs">
        <QueryComposer
          value={followUpDraft}
          onChange={onFollowUpChange}
          onSubmit={() => onSubmitFollowUp(followUpDraft)}
          onCancel={onCancel}
          isLoading={isLoading}
          settings={settings}
          onUpdateSettings={onUpdateSettings}
          variant="compact"
          rows={2}
          placeholder="Ask another research question..."
        />
      </div>
    </div>
  );
}
