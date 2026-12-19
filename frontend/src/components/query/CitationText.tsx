import React from "react";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type { CitationRecord, ReconciledCitation } from "@/types/api";

// Matches full [Doc i | ID: chunk_id], simple [Doc i], or standalone [ID: chunk_id] / [arxiv#chunk]
const CITATION_TOKEN_REGEX =
  /(\[\s*Doc(?:ument)?\s+\d+\s*\|\s*ID:\s*[a-zA-Z0-9_\-.#]+(?:\s*\|\s*[^\]]+)?\s*\]|\[\s*Doc(?:ument)?\s+\d+\s*\]|\[\s*(?:ID:\s*)?[0-9]{4}\.[0-9]{4,5}(?:v[0-9]+)?(?:#c[0-9]+_[a-f0-9]+|_chunk_[0-9]+)\s*\])/gi;

interface CitationTextProps {
  text: string;
  citations: CitationRecord[];
  reconciled: ReconciledCitation[];
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
}

export function CitationText({
  text,
  citations,
  reconciled,
  selectedChunkId,
  onSelectChunk,
}: CitationTextProps) {
  const reconciledByRaw = new Map<string, ReconciledCitation>();
  for (const item of reconciled) {
    reconciledByRaw.set(item.raw_citation, item);
  }

  const recordByRaw = new Map<string, CitationRecord>();
  for (const cit of citations) {
    recordByRaw.set(cit.raw_citation, cit);
  }

  const blocks = text.split(/\n{2,}/);

  return (
    <div className="space-y-3.5 text-[15px] leading-7 text-[var(--text-primary)] max-w-[74ch]">
      {blocks.map((block, bIdx) => {
        const lines = block
          .split("\n")
          .map((l) => l.trimEnd())
          .filter(Boolean);

        const isBulletList = lines.length > 0 && lines.every((l) => /^[-*]\s+/.test(l.trim()));
        const isOrderedList = lines.length > 0 && lines.every((l) => /^\d+\.\s+/.test(l.trim()));

        if (isBulletList) {
          return (
            <ul key={bIdx} className="list-disc space-y-1.5 pl-5">
              {lines.map((line, lIdx) => (
                <li key={lIdx}>
                  {renderInlineWithCitations(
                    line.trim().replace(/^[-*]\s+/, ""),
                    reconciledByRaw,
                    recordByRaw,
                    selectedChunkId,
                    onSelectChunk
                  )}
                </li>
              ))}
            </ul>
          );
        }

        if (isOrderedList) {
          return (
            <ol key={bIdx} className="list-decimal space-y-1.5 pl-5">
              {lines.map((line, lIdx) => (
                <li key={lIdx}>
                  {renderInlineWithCitations(
                    line.trim().replace(/^\d+\.\s+/, ""),
                    reconciledByRaw,
                    recordByRaw,
                    selectedChunkId,
                    onSelectChunk
                  )}
                </li>
              ))}
            </ol>
          );
        }

        return (
          <p key={bIdx} className="whitespace-pre-line">
            {renderInlineWithCitations(
              block.trim(),
              reconciledByRaw,
              recordByRaw,
              selectedChunkId,
              onSelectChunk
            )}
          </p>
        );
      })}
    </div>
  );
}

function renderInlineWithCitations(
  segment: string,
  reconciledByRaw: Map<string, ReconciledCitation>,
  recordByRaw: Map<string, CitationRecord>,
  selectedChunkId: string | null,
  onSelectChunk: (chunkId: string) => void
): React.ReactNode[] {
  const parts = segment.split(CITATION_TOKEN_REGEX);
  return parts.map((part, idx) => {
    if (!part) return null;

    const isCitation = new RegExp(`^${CITATION_TOKEN_REGEX.source}$`, "i").test(part);
    if (!isCitation) {
      return <React.Fragment key={idx}>{renderInlineFormatting(part)}</React.Fragment>;
    }

    const rec = reconciledByRaw.get(part);
    const cit = recordByRaw.get(part);
    const targetChunkId = rec?.actual_chunk_id ?? cit?.chunk_id ?? null;
    const docNum = rec?.actual_doc_index ?? cit?.doc_index ?? null;
    const status = rec?.status ?? (cit?.level1_valid ? "VALID_ALIGNED" : "UNRESOLVED");

    const isSelected = Boolean(targetChunkId && selectedChunkId === targetChunkId);
    const isWarning = status === "RECONCILED_SWAP" || status === "INDEX_ONLY";
    const isInvalid = status === "CHUNK_MISMATCH" || status === "UNRESOLVED";

    const label =
      docNum !== null
        ? status === "RECONCILED_SWAP" && rec?.emitted_doc_index
          ? `Doc ${docNum}*`
          : `Doc ${docNum}`
        : "Unresolved";

    return (
      <Tooltip key={idx}>
        <TooltipTrigger asChild>
          <button
            type="button"
            disabled={!targetChunkId}
            onClick={() => {
              if (targetChunkId) onSelectChunk(targetChunkId);
            }}
            className={cn(
              "mx-0.5 inline-flex items-center rounded-md border px-1.5 py-0.5 font-mono text-[11px] font-medium leading-none align-baseline transition-colors",
              targetChunkId ? "cursor-pointer" : "cursor-default",
              isSelected
                ? "border-[var(--accent)] bg-[var(--accent)] text-[var(--accent-foreground)]"
                : isInvalid
                  ? "border-[var(--status-danger-border)] bg-[var(--status-danger-bg)] text-[var(--status-danger)]"
                  : isWarning
                    ? "border-[var(--status-warning-border)] bg-[var(--status-warning-bg)] text-[var(--status-warning)]"
                    : "border-[var(--accent)]/35 bg-[var(--accent-soft)] text-[var(--accent)] hover:border-[var(--accent)]"
            )}
          >
            {label}
          </button>
        </TooltipTrigger>
        <TooltipContent side="top" className="max-w-sm space-y-1">
          <div className="font-mono text-[11px] text-[var(--text-primary)]">{part}</div>
          {cit?.paper_title && (
            <div className="text-xs font-medium text-[var(--text-primary)]">
              {cit.paper_title}
            </div>
          )}
          <div className="text-[11px] text-[var(--text-secondary)]">
            {rec?.explanation || cit?.level1_failure_reason || "Click to inspect source chunk"}
          </div>
          {cit?.level2_evaluated && (
            <div className="font-mono text-[10px] text-[var(--text-secondary)]">
              Lexical overlap: {(cit.level2_token_overlap_ratio * 100).toFixed(1)}% (
              {cit.level2_shared_terms_count} shared terms)
            </div>
          )}
        </TooltipContent>
      </Tooltip>
    );
  });
}

function renderInlineFormatting(text: string): React.ReactNode[] {
  const segments = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g);
  return segments.map((seg, i) => {
    if (seg.startsWith("**") && seg.endsWith("**") && seg.length > 4) {
      return (
        <strong key={i} className="font-semibold text-[var(--text-primary)]">
          {seg.slice(2, -2)}
        </strong>
      );
    }
    if (seg.startsWith("`") && seg.endsWith("`") && seg.length > 2) {
      return (
        <code
          key={i}
          className="rounded bg-[var(--surface-elevated)] px-1 py-0.5 font-mono text-[13px] text-[var(--text-primary)]"
        >
          {seg.slice(1, -1)}
        </code>
      );
    }
    return <React.Fragment key={i}>{seg}</React.Fragment>;
  });
}
