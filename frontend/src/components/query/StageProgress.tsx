import { useEffect, useState } from "react";
import { Check, Loader2 } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { QueryStageId } from "@/types/api";

const PIPELINE_STAGES: { id: QueryStageId; label: string }[] = [
  { id: "understanding_question", label: "Understanding question" },
  { id: "retrieving_research", label: "Retrieving relevant research" },
  { id: "preparing_evidence", label: "Preparing evidence" },
  { id: "generating_response", label: "Generating response" },
  { id: "validating_citations", label: "Validating citations" },
];

interface StageProgressProps {
  currentStage: QueryStageId | null;
  completedStages: QueryStageId[];
}

export function StageProgress({ currentStage, completedStages }: StageProgressProps) {
  const [elapsedSeconds, setElapsedSeconds] = useState(0);

  useEffect(() => {
    setElapsedSeconds(0);
    const start = Date.now();
    const id = window.setInterval(() => {
      setElapsedSeconds((Date.now() - start) / 1000);
    }, 200);
    return () => window.clearInterval(id);
  }, []);

  return (
    <Card>
      <CardContent className="p-5 space-y-4">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Loader2 className="h-4 w-4 animate-spin text-[var(--accent)]" />
            <span className="text-sm font-medium text-[var(--text-primary)]">
              Running grounded RAG pipeline
            </span>
          </div>
          <span className="font-mono text-xs text-[var(--text-secondary)]">
            {elapsedSeconds.toFixed(1)}s elapsed
          </span>
        </div>

        <ol className="space-y-2.5">
          {PIPELINE_STAGES.map((stage, idx) => {
            const isCompleted = completedStages.includes(stage.id);
            const isCurrent = currentStage === stage.id && !isCompleted;

            return (
              <li
                key={stage.id}
                className={cn(
                  "flex items-center gap-3 rounded-lg border px-3 py-2 text-xs transition-colors",
                  isCurrent
                    ? "border-[var(--accent)]/40 bg-[var(--accent-soft)] text-[var(--text-primary)]"
                    : isCompleted
                      ? "border-[var(--status-success-border)] bg-[var(--status-success-bg)] text-[var(--text-primary)]"
                      : "border-[var(--border)]/60 bg-[var(--bg)]/40 text-[var(--text-secondary)]"
                )}
              >
                <span
                  className={cn(
                    "flex h-5 w-5 shrink-0 items-center justify-center rounded-full font-mono text-[10px]",
                    isCompleted
                      ? "bg-[var(--status-success)] text-white"
                      : isCurrent
                        ? "bg-[var(--accent)] text-[var(--accent-foreground)]"
                        : "bg-[var(--surface-elevated)] text-[var(--text-secondary)]"
                  )}
                >
                  {isCompleted ? (
                    <Check className="h-3 w-3" />
                  ) : isCurrent ? (
                    <Loader2 className="h-3 w-3 animate-spin" />
                  ) : (
                    idx + 1
                  )}
                </span>
                <span className="font-medium">{stage.label}</span>
              </li>
            );
          })}
        </ol>

        <p className="text-[11px] text-[var(--text-secondary)]">
          Local CPU inference with <span className="font-mono">qwen2.5:3b</span> typically takes
          15–40 seconds for substantive answers (under 1s when abstaining).
        </p>
      </CardContent>
    </Card>
  );
}
