import { ArrowUp, Loader2, Square } from "lucide-react";
import type { KeyboardEvent } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { QuerySettingsConfig } from "@/types/api";

interface QueryPreset {
  id: string;
  label: string;
  top_k: number;
  max_context_tokens: number;
  title: string;
}

const RETRIEVAL_PRESETS: QueryPreset[] = [
  {
    id: "fast",
    label: "Fast · Top-5",
    top_k: 5,
    max_context_tokens: 2800,
    title: "Quick focused lookup (5 chunks, 2,800 tok; auto-expands if needed)",
  },
  {
    id: "balanced",
    label: "Balanced · Top-10",
    top_k: 10,
    max_context_tokens: 3200,
    title: "Recommended default (10 chunks, 3,200 tok)",
  },
  {
    id: "deep",
    label: "Deep · Top-15",
    top_k: 15,
    max_context_tokens: 4400,
    title: "Broader multi-paper synthesis (15 chunks, 4,400 tok)",
  },
];

interface QueryComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onCancel?: () => void;
  isLoading?: boolean;
  placeholder?: string;
  rows?: number;
  settings?: QuerySettingsConfig;
  onUpdateSettings?: (patch: Partial<QuerySettingsConfig>) => void;
  variant?: "hero" | "compact";
  autoFocus?: boolean;
}

export function QueryComposer({
  value,
  onChange,
  onSubmit,
  onCancel,
  isLoading = false,
  placeholder = "Ask a research question across 30 indexed ML papers...",
  rows = 3,
  settings,
  onUpdateSettings,
  variant = "hero",
  autoFocus = false,
}: QueryComposerProps) {
  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (!isLoading && value.trim()) {
        onSubmit();
      }
    }
  };

  const activePreset = settings
    ? RETRIEVAL_PRESETS.find(
        (p) =>
          p.top_k === settings.top_k &&
          p.max_context_tokens === settings.max_context_tokens
      )
    : undefined;

  return (
    <div
      className={cn(
        "rounded-xl border border-[var(--border)] bg-[var(--surface)] transition-colors focus-within:border-[var(--accent)]",
        variant === "hero" ? "p-3.5 shadow-sm" : "p-2.5"
      )}
    >
      <textarea
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        rows={rows}
        autoFocus={autoFocus}
        disabled={isLoading}
        placeholder={placeholder}
        aria-label="Research question"
        className="w-full resize-none bg-transparent px-1.5 py-1 text-sm leading-relaxed text-[var(--text-primary)] placeholder:text-[var(--text-secondary)] focus:outline-none disabled:opacity-60"
      />

      <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--border)]/60 pt-2.5">
        <div className="flex flex-wrap items-center gap-1.5 font-mono text-[11px] text-[var(--text-secondary)]">
          {settings && onUpdateSettings ? (
            <>
              <div
                className="inline-flex flex-wrap items-center gap-1"
                role="group"
                aria-label="Retrieval depth preset"
              >
                {RETRIEVAL_PRESETS.map((preset) => {
                  const isActive = activePreset?.id === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      disabled={isLoading}
                      title={preset.title}
                      onClick={() =>
                        onUpdateSettings({
                          top_k: preset.top_k,
                          max_context_tokens: preset.max_context_tokens,
                        })
                      }
                      className={cn(
                        "rounded-md border px-2 py-0.5 text-[10px] transition-colors cursor-pointer disabled:opacity-50",
                        isActive
                          ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)] font-medium"
                          : "border-[var(--border)] bg-[var(--bg)]/50 text-[var(--text-secondary)] hover:border-[var(--accent)]/50 hover:text-[var(--text-primary)]"
                      )}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
              {!activePreset && (
                <span className="rounded-md border border-[var(--accent)]/40 bg-[var(--accent-soft)]/50 px-1.5 py-0.5 text-[10px] text-[var(--accent)]">
                  Custom · Top-{settings.top_k} · {settings.max_context_tokens.toLocaleString()} tok
                </span>
              )}
              {settings.enable_rerank && (
                <span className="text-[10px] text-[var(--accent)]">· Rerank On</span>
              )}
            </>
          ) : (
            settings && (
              <>
                <span>Top-{settings.top_k}</span>
                <span>·</span>
                <span>{settings.enable_rerank ? "Cross-Encoder On" : "Hybrid RRF"}</span>
                <span>·</span>
                <span>{settings.max_context_tokens.toLocaleString()} tok</span>
              </>
            )
          )}
          <span className="hidden md:inline text-[var(--text-secondary)]/70">
            · Enter to send
          </span>
        </div>

        <div className="flex items-center gap-2">
          {isLoading && onCancel ? (
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={onCancel}
              className="gap-1.5"
            >
              <Square className="h-3 w-3 fill-current" />
              Stop
            </Button>
          ) : (
            <Button
              type="button"
              size={variant === "hero" ? "default" : "sm"}
              onClick={onSubmit}
              disabled={isLoading || !value.trim()}
              aria-label="Submit research question"
            >
              {isLoading ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <ArrowUp className="h-4 w-4" />
              )}
              <span>{variant === "hero" ? "Run query" : "Ask"}</span>
            </Button>
          )}
        </div>
      </div>
    </div>
  );
}
