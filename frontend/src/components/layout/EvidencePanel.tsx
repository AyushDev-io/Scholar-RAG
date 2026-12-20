import { useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronRight,
  Copy,
  FileText,
  PanelRightClose,
  SlidersHorizontal,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn, formatPaperTitle } from "@/lib/utils";
import type { PipelineChunkItem, QueryResponse } from "@/types/api";

interface EvidencePanelProps {
  queryResult: QueryResponse | null;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
  onCollapse?: () => void;
  onOpenInspector?: () => void;
}

export function EvidencePanel({
  queryResult,
  selectedChunkId,
  onSelectChunk,
  onCollapse,
  onOpenInspector,
}: EvidencePanelProps) {
  const [activeTab, setActiveTab] = useState<string>("sources");
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const itemRefs = useRef<Record<string, HTMLButtonElement | null>>({});

  // When a citation is clicked in the answer, switch to Retrieved Sources and scroll the chunk into view
  useEffect(() => {
    if (!selectedChunkId || !queryResult) return;
    setActiveTab("sources");
    const targetEl = itemRefs.current[selectedChunkId];
    if (targetEl) {
      targetEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }, [selectedChunkId, queryResult]);

  const chunks = queryResult?.retrieved_chunks ?? [];
  const activeChunk: PipelineChunkItem | null =
    chunks.find((c) => c.chunk_id === selectedChunkId) ?? chunks[0] ?? null;

  const citationsForActiveChunk =
    queryResult && activeChunk
      ? queryResult.reconciled_citations
          .map((rc, idx) => ({
            reconciled: rc,
            record: queryResult.citation_summary.citations[idx],
          }))
          .filter((pair) => pair.reconciled.actual_chunk_id === activeChunk.chunk_id)
      : [];

  const handleCopyChunkId = async (chunkId: string) => {
    try {
      await navigator.clipboard.writeText(chunkId);
      setCopiedId(chunkId);
      window.setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <aside
      aria-label="Evidence Explorer"
      className="flex h-full w-full flex-col bg-[var(--surface)] text-[var(--text-primary)]"
    >
      {/* Panel Header */}
      <div className="flex items-center justify-between border-b border-[var(--border)] px-4 py-3">
        <div className="flex items-center gap-2">
          <BookOpen className="h-4 w-4 text-[var(--accent)]" />
          <h2 className="text-sm font-semibold tracking-tight">Evidence</h2>
          {queryResult && (
            <Badge variant="neutral" className="font-mono text-[10px]">
              {chunks.length} chunks
            </Badge>
          )}
        </div>
        {onCollapse && (
          <Button
            variant="ghost"
            size="icon"
            onClick={onCollapse}
            aria-label="Collapse evidence panel"
            title="Collapse evidence panel"
          >
            <PanelRightClose className="h-4 w-4" />
          </Button>
        )}
      </div>

      <Tabs
        value={activeTab}
        onValueChange={setActiveTab}
        className="flex flex-1 flex-col min-h-0 px-4 pt-2"
      >
        <TabsList className="w-full justify-start">
          <TabsTrigger value="sources">Retrieved Sources</TabsTrigger>
          <TabsTrigger value="pipeline">Retrieval Pipeline</TabsTrigger>
          <TabsTrigger value="details">Details</TabsTrigger>
        </TabsList>

        <div className="flex-1 overflow-y-auto py-3 pr-0.5">
          {/* Tab 1: Retrieved Sources + Source Preview */}
          <TabsContent value="sources" className="mt-0 space-y-3">
            {!queryResult || chunks.length === 0 ? (
              <EmptyEvidenceState
                icon={FileText}
                title="No evidence loaded"
                body="Submit a research question to inspect retrieved paper passages, chunk identifiers, and citation-to-evidence mappings."
              />
            ) : (
              <>
                <div className="space-y-2">
                  {chunks.map((chunk) => {
                    const isSelected = activeChunk?.chunk_id === chunk.chunk_id;
                    const isCited = queryResult.reconciled_citations.some(
                      (rc) => rc.actual_chunk_id === chunk.chunk_id
                    );

                    return (
                      <button
                        key={chunk.chunk_id}
                        ref={(el) => {
                          itemRefs.current[chunk.chunk_id] = el;
                        }}
                        type="button"
                        onClick={() => onSelectChunk(chunk.chunk_id)}
                        className={cn(
                          "w-full rounded-lg border p-2.5 text-left transition-colors cursor-pointer",
                          isSelected
                            ? "border-[var(--accent)] bg-[var(--accent-soft)]/70"
                            : "border-[var(--border)] bg-[var(--bg)]/50 hover:border-[var(--accent)]/50"
                        )}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-start gap-2 min-w-0">
                            <span
                              className={cn(
                                "mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full font-mono text-[10px] font-semibold",
                                isSelected
                                  ? "bg-[var(--accent)] text-[var(--accent-foreground)]"
                                  : "bg-[var(--surface-elevated)] text-[var(--text-primary)]"
                              )}
                            >
                              {chunk.doc_index ?? chunk.rank}
                            </span>
                            <div className="min-w-0">
                              <div className="text-xs font-medium leading-snug text-[var(--text-primary)] line-clamp-2">
                                {formatPaperTitle(chunk.title)}
                              </div>
                              <div className="mt-1 flex flex-wrap items-center gap-1.5 font-mono text-[10px] text-[var(--text-secondary)]">
                                <span>Rank #{chunk.rank}</span>
                                <span>·</span>
                                <span>Score: {chunk.score.toFixed(4)}</span>
                                {isCited && (
                                  <>
                                    <span>·</span>
                                    <span className="text-[var(--status-success)] font-medium">
                                      Cited
                                    </span>
                                  </>
                                )}
                              </div>
                            </div>
                          </div>
                          <ChevronRight
                            className={cn(
                              "h-3.5 w-3.5 shrink-0 text-[var(--text-secondary)] transition-transform",
                              isSelected && "rotate-90 text-[var(--accent)]"
                            )}
                          />
                        </div>
                      </button>
                    );
                  })}
                </div>

                {/* Source Preview & Full Supporting Text */}
                {activeChunk && (
                  <div className="rounded-xl border border-[var(--border)] bg-[var(--bg)]/70 p-3.5 space-y-3">
                    <div className="flex items-center justify-between gap-2 border-b border-[var(--border)]/70 pb-2">
                      <div className="flex items-center gap-1.5">
                        <FileText className="h-3.5 w-3.5 text-[var(--accent)]" />
                        <span className="text-xs font-semibold text-[var(--text-primary)]">
                          Source Preview · Doc {activeChunk.doc_index ?? activeChunk.rank}
                        </span>
                      </div>
                      <a
                        href={`https://arxiv.org/abs/${activeChunk.arxiv_id}`}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--accent)] hover:underline"
                      >
                        View paper
                        <ArrowUpRight className="h-3 w-3" />
                      </a>
                    </div>

                    <div className="space-y-1">
                      <div className="text-xs font-medium leading-snug text-[var(--text-primary)]">
                        {formatPaperTitle(activeChunk.title)}
                      </div>
                      {activeChunk.authors.length > 0 && (
                        <div className="text-[11px] text-[var(--text-secondary)]">
                          {activeChunk.authors.slice(0, 3).join(", ")}
                          {activeChunk.authors.length > 3 ? " et al." : ""}
                        </div>
                      )}
                      <div className="flex flex-wrap items-center gap-x-2 gap-y-1 pt-0.5 font-mono text-[10px] text-[var(--text-secondary)]">
                        <span>arXiv:{activeChunk.arxiv_id}</span>
                        <span>·</span>
                        <span>{activeChunk.section}</span>
                        <span>·</span>
                        <span>
                          pp. {activeChunk.page_start}-{activeChunk.page_end}
                        </span>
                      </div>
                      <div className="flex items-center justify-between gap-2 pt-1">
                        <span className="truncate font-mono text-[10px] text-[var(--text-secondary)]">
                          ID: {activeChunk.chunk_id}
                        </span>
                        <button
                          type="button"
                          onClick={() => void handleCopyChunkId(activeChunk.chunk_id)}
                          className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[10px] text-[var(--text-secondary)] hover:bg-[var(--surface-elevated)] hover:text-[var(--text-primary)] cursor-pointer"
                          aria-label="Copy chunk ID"
                        >
                          {copiedId === activeChunk.chunk_id ? (
                            <>
                              <Check className="h-3 w-3 text-[var(--status-success)]" />
                              Copied
                            </>
                          ) : (
                            <>
                              <Copy className="h-3 w-3" />
                              Copy ID
                            </>
                          )}
                        </button>
                      </div>
                    </div>

                    {/* Full supporting text */}
                    <div className="max-h-60 overflow-y-auto rounded-lg border border-[var(--border)] bg-[var(--surface)] p-3 text-xs leading-relaxed text-[var(--text-primary)] whitespace-pre-wrap">
                      {activeChunk.text}
                    </div>

                    {/* Modality Scores */}
                    <div className="grid grid-cols-2 gap-1.5 font-mono text-[10px] text-[var(--text-secondary)]">
                      <div className="rounded border border-[var(--border)]/80 bg-[var(--surface)] px-2 py-1">
                        RRF:{" "}
                        {activeChunk.rrf_score !== null ? activeChunk.rrf_score.toFixed(4) : "—"}
                      </div>
                      <div className="rounded border border-[var(--border)]/80 bg-[var(--surface)] px-2 py-1">
                        Dense:{" "}
                        {activeChunk.dense_rank !== null
                          ? `#${activeChunk.dense_rank} (${activeChunk.dense_score?.toFixed(3) ?? "—"})`
                          : "—"}
                      </div>
                      <div className="rounded border border-[var(--border)]/80 bg-[var(--surface)] px-2 py-1">
                        BM25:{" "}
                        {activeChunk.sparse_rank !== null
                          ? `#${activeChunk.sparse_rank} (${activeChunk.sparse_score?.toFixed(2) ?? "—"})`
                          : "—"}
                      </div>
                      <div className="rounded border border-[var(--border)]/80 bg-[var(--surface)] px-2 py-1">
                        CE Logit:{" "}
                        {activeChunk.cross_encoder_score !== null
                          ? activeChunk.cross_encoder_score.toFixed(3)
                          : "Off"}
                      </div>
                    </div>

                    {/* Citation-to-evidence mapping for this chunk */}
                    {citationsForActiveChunk.length > 0 && (
                      <div className="space-y-1.5 border-t border-[var(--border)]/70 pt-2">
                        <div className="text-[11px] font-medium text-[var(--text-primary)]">
                          Mapped Answer Claims ({citationsForActiveChunk.length})
                        </div>
                        {citationsForActiveChunk.map(({ reconciled, record }, idx) => (
                          <div
                            key={idx}
                            className="rounded-md border border-[var(--border)] bg-[var(--surface)] p-2 space-y-1"
                          >
                            <div className="flex items-center justify-between gap-1.5">
                              <span className="font-mono text-[10px] text-[var(--accent)] truncate">
                                {reconciled.reconciled_tag}
                              </span>
                              <Badge
                                variant={
                                  reconciled.status === "VALID_ALIGNED" ? "success" : "warning"
                                }
                                className="text-[9px]"
                              >
                                {reconciled.status}
                              </Badge>
                            </div>
                            {record?.claim_text && (
                              <p className="text-[11px] leading-snug text-[var(--text-secondary)]">
                                “{record.claim_text}”
                              </p>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </>
            )}
          </TabsContent>

          {/* Tab 2: Retrieval Pipeline Quick Summary */}
          <TabsContent value="pipeline" className="mt-0 space-y-3">
            {!queryResult ? (
              <EmptyEvidenceState
                icon={SlidersHorizontal}
                title="Pipeline trace inactive"
                body="Dense (BGE), sparse (BM25), RRF fusion, and optional cross-encoder scores appear here after running a query."
              />
            ) : (
              <div className="space-y-3 text-xs">
                <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 p-3 space-y-2">
                  <div className="font-medium text-[var(--text-primary)]">Execution Stages</div>
                  <div className="font-mono text-[11px] text-[var(--text-secondary)] space-y-1.5">
                    <div className="flex justify-between gap-2">
                      <span>1. Dense ({queryResult.pipeline.dense_candidates.length})</span>
                      <span>{queryResult.latencies.dense_ms.toFixed(1)} ms</span>
                    </div>
                    <div className="flex justify-between gap-2">
                      <span>2. Sparse BM25 ({queryResult.pipeline.sparse_candidates.length})</span>
                      <span>{queryResult.latencies.sparse_ms.toFixed(1)} ms</span>
                    </div>
                    <div className="flex justify-between gap-2">
                      <span>
                        3. RRF (k={queryResult.pipeline.rrf_k}, pool{" "}
                        {queryResult.pipeline.rrf_candidates.length})
                      </span>
                      <span>{queryResult.latencies.rrf_ms.toFixed(1)} ms</span>
                    </div>
                    <div className="flex justify-between gap-2">
                      <span>4. Cross-Encoder</span>
                      <span>
                        {queryResult.pipeline.rerank_enabled
                          ? `${(queryResult.latencies.rerank_s * 1000).toFixed(0)} ms`
                          : "Disabled"}
                      </span>
                    </div>
                    <div className="flex justify-between gap-2">
                      <span>5. Context Budget</span>
                      <span>
                        {queryResult.context_budget.included_chunks_count}/
                        {queryResult.context_budget.total_candidate_chunks} chunks
                      </span>
                    </div>
                  </div>
                </div>

                {onOpenInspector && (
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={onOpenInspector}
                    className="w-full"
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    Open full Retrieval Inspector
                  </Button>
                )}
              </div>
            )}
          </TabsContent>

          {/* Tab 3: Citation Audit & Context Details */}
          <TabsContent value="details" className="mt-0 space-y-3">
            {!queryResult ? (
              <EmptyEvidenceState
                icon={BookOpen}
                title="Citation audit & context details"
                body="Citation verification records, token budget usage, and execution timers will appear here once a query completes."
              />
            ) : (
              <div className="space-y-3">
                <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 p-3 font-mono text-[11px] space-y-1.5 text-[var(--text-secondary)]">
                  <div className="font-sans text-xs font-medium text-[var(--text-primary)] mb-1">
                    Context & Latency
                  </div>
                  <div className="flex justify-between">
                    <span>Context tokens</span>
                    <span>
                      {queryResult.context_budget.estimated_context_tokens} /{" "}
                      {queryResult.context_budget.max_context_tokens}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Omitted chunks</span>
                    <span>{queryResult.context_budget.omitted_chunks_count}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Retrieval</span>
                    <span>{(queryResult.latencies.retrieval_s * 1000).toFixed(1)} ms</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Generation</span>
                    <span>{queryResult.latencies.generation_s.toFixed(2)} s</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Total latency</span>
                    <span>{queryResult.latencies.total_s.toFixed(2)} s</span>
                  </div>
                </div>

                {/* Citation Audit Table */}
                <div className="space-y-2">
                  <div className="text-xs font-medium text-[var(--text-primary)]">
                    Citation Audit ({queryResult.reconciled_citations.length})
                  </div>
                  {queryResult.reconciled_citations.length === 0 ? (
                    <p className="text-[11px] text-[var(--text-secondary)]">
                      {queryResult.abstained
                        ? "Query abstained: no citations expected."
                        : "No citations emitted in response."}
                    </p>
                  ) : (
                    queryResult.reconciled_citations.map((rc, idx) => {
                      const cit = queryResult.citation_summary.citations[idx];
                      return (
                        <button
                          key={idx}
                          type="button"
                          disabled={!rc.actual_chunk_id}
                          onClick={() => {
                            if (rc.actual_chunk_id) onSelectChunk(rc.actual_chunk_id);
                          }}
                          className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 p-2.5 text-left space-y-1 hover:border-[var(--accent)]/60 disabled:opacity-70 cursor-pointer"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate font-mono text-[10px] text-[var(--text-primary)]">
                              {rc.raw_citation}
                            </span>
                            <Badge
                              variant={
                                rc.status === "VALID_ALIGNED"
                                  ? "success"
                                  : rc.status === "RECONCILED_SWAP" || rc.status === "INDEX_ONLY"
                                    ? "warning"
                                    : "danger"
                              }
                              className="text-[9px]"
                            >
                              {rc.status}
                            </Badge>
                          </div>
                          <p className="text-[11px] leading-snug text-[var(--text-secondary)]">
                            {rc.explanation}
                          </p>
                          {cit && (
                            <div className="font-mono text-[10px] text-[var(--text-secondary)]">
                              L2 overlap:{" "}
                              {cit.level2_evaluated
                                ? `${(cit.level2_token_overlap_ratio * 100).toFixed(1)}%`
                                : "N/A"}{" "}
                              · L3: {cit.level3_status}
                            </div>
                          )}
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            )}
          </TabsContent>
        </div>
      </Tabs>
    </aside>
  );
}

function EmptyEvidenceState({
  icon: Icon,
  title,
  body,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  body: string;
}) {
  return (
    <div className="rounded-xl border border-dashed border-[var(--border)] bg-[var(--bg)]/40 p-5 text-center space-y-2">
      <div className="mx-auto flex h-9 w-9 items-center justify-center rounded-lg bg-[var(--surface-elevated)] text-[var(--text-secondary)]">
        <Icon className="h-4 w-4" />
      </div>
      <div className="text-xs font-medium text-[var(--text-primary)]">{title}</div>
      <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">{body}</p>
    </div>
  );
}
