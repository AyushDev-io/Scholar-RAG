import { BookOpen, Database, Layers, SlidersHorizontal, Sparkles } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { QueryComposer } from "@/components/query/QueryComposer";
import type { CorpusStats, QuerySettingsConfig, SuggestedQuestion } from "@/types/api";

interface HomeLandingProps {
  draftQuestion: string;
  onDraftChange: (value: string) => void;
  onSubmitQuestion: (question: string) => void;
  isLoading: boolean;
  settings: QuerySettingsConfig;
  onUpdateSettings: (patch: Partial<QuerySettingsConfig>) => void;
  corpusStats: CorpusStats | null;
  suggestedQuestions: SuggestedQuestion[];
}

const TYPE_LABEL: Record<string, string> = {
  single_hop: "Single-Hop",
  multi_chunk: "Multi-Chunk",
  unanswerable: "Unanswerable Control",
};

export function HomeLanding({
  draftQuestion,
  onDraftChange,
  onSubmitQuestion,
  isLoading,
  settings,
  onUpdateSettings,
  corpusStats,
  suggestedQuestions,
}: HomeLandingProps) {
  const totalPapers = corpusStats?.total_papers ?? 30;
  const totalChunks = corpusStats?.total_chunks ?? 1924;

  return (
    <div className="flex min-h-full flex-col items-center justify-center py-6 sm:py-10">
      <div className="w-full max-w-2xl space-y-7">
        {/* Hero */}
        <div className="space-y-3 text-center">
          <div className="inline-flex items-center gap-2 rounded-full border border-[var(--border)] bg-[var(--surface)] px-3 py-1 text-xs font-medium text-[var(--text-secondary)]">
            <BookOpen className="h-3.5 w-3.5 text-[var(--accent)]" />
            <span>ScholarRAG · Grounded Scientific RAG</span>
          </div>

          <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-[var(--text-primary)]">
            Explore research with AI.
          </h1>
          <p className="text-sm sm:text-base text-[var(--text-secondary)]">
            Ask complex questions. Discover evidence. Understand research.
          </p>
        </div>

        {/* Query Input */}
        <QueryComposer
          value={draftQuestion}
          onChange={onDraftChange}
          onSubmit={() => onSubmitQuestion(draftQuestion)}
          isLoading={isLoading}
          settings={settings}
          onUpdateSettings={onUpdateSettings}
          variant="hero"
          rows={3}
          autoFocus
        />

        {/* Suggested Research Questions */}
        {suggestedQuestions.length > 0 && (
          <div className="space-y-2.5">
            <div className="flex items-center gap-1.5 text-xs font-medium text-[var(--text-secondary)]">
              <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
              <span>Benchmark questions from scholarrag_eval_v1</span>
            </div>

            <div className="grid gap-2.5 sm:grid-cols-2">
              {suggestedQuestions.map((item) => (
                <button
                  key={item.question_id}
                  type="button"
                  disabled={isLoading}
                  onClick={() => {
                    onDraftChange(item.question);
                    onSubmitQuestion(item.question);
                  }}
                  className="group flex flex-col justify-between gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3.5 text-left transition-colors hover:border-[var(--accent)]/60 hover:bg-[var(--surface-elevated)]/60 disabled:opacity-50 cursor-pointer"
                >
                  <p className="text-xs leading-relaxed text-[var(--text-primary)] line-clamp-3">
                    {item.question}
                  </p>
                  <div className="flex items-center justify-between gap-2 pt-1">
                    <span className="font-mono text-[10px] text-[var(--text-secondary)]">
                      {item.question_id} · {item.topic.split("&")[0].trim()}
                    </span>
                    <Badge
                      variant={item.question_type === "unanswerable" ? "warning" : "neutral"}
                      className="text-[10px]"
                    >
                      {TYPE_LABEL[item.question_type] ?? item.question_type}
                    </Badge>
                  </div>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* Verified Corpus Information */}
        <div className="flex flex-wrap items-center justify-center gap-x-4 gap-y-2 pt-1 text-xs text-[var(--text-secondary)]">
          <span className="inline-flex items-center gap-1.5">
            <Layers className="h-3.5 w-3.5 text-[var(--accent)]" />
            {totalPapers} indexed papers
          </span>
          <span aria-hidden="true">·</span>
          <span className="inline-flex items-center gap-1.5 font-mono">
            <Database className="h-3.5 w-3.5 text-[var(--accent)]" />
            {totalChunks.toLocaleString()} text chunks
          </span>
          <span aria-hidden="true">·</span>
          <span className="inline-flex items-center gap-1.5">
            <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--accent)]" />
            Hybrid retrieval
          </span>
        </div>
      </div>
    </div>
  );
}
