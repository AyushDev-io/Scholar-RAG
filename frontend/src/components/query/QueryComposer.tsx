import { ArrowUp, Loader2, Square } from "lucide-react";
import type { KeyboardEvent } from "react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { QuerySettingsConfig } from "@/types/api";

interface QueryComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  onCancel?: () => void;
  isLoading?: boolean;
  placeholder?: string;
  rows?: number;
  settings?: QuerySettingsConfig;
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
        <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-[var(--text-secondary)]">
          {settings && (
            <>
              <span>Top-{settings.top_k}</span>
              <span>·</span>
              <span>{settings.enable_rerank ? "Cross-Encoder On" : "Hybrid RRF"}</span>
              <span>·</span>
              <span>{settings.max_context_tokens.toLocaleString()} tok</span>
            </>
          )}
          <span className="hidden sm:inline text-[var(--text-secondary)]/70">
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
