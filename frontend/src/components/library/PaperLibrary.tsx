import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowUpRight,
  BookOpen,
  ChevronDown,
  ChevronRight,
  Database,
  Layers,
  Lock,
  RefreshCw,
  Search,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { cn, formatPaperTitle } from "@/lib/utils";
import type { CorpusStats, PaperRecord } from "@/types/api";

interface PaperLibraryProps {
  papers: PaperRecord[];
  corpusStats: CorpusStats | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

export function PaperLibrary({
  papers,
  corpusStats,
  loading,
  error,
  onRetry,
}: PaperLibraryProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCategory, setSelectedCategory] = useState<string>("all");
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const categories = useMemo(() => {
    const counts = new Map<string, number>();
    for (const paper of papers) {
      const cat = paper.primary_category || "unknown";
      counts.set(cat, (counts.get(cat) ?? 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
  }, [papers]);

  const filteredPapers = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return papers.filter((paper) => {
      if (selectedCategory !== "all" && paper.primary_category !== selectedCategory) {
        return false;
      }
      if (!q) return true;
      return (
        paper.title.toLowerCase().includes(q) ||
        paper.arxiv_id.toLowerCase().includes(q) ||
        paper.authors.some((a) => a.toLowerCase().includes(q)) ||
        paper.abstract.toLowerCase().includes(q) ||
        paper.categories.some((c) => c.toLowerCase().includes(q))
      );
    });
  }, [papers, searchQuery, selectedCategory]);

  return (
    <div className="space-y-5 pb-6">
      {/* Header & Read-only Collection Overview */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
              Paper Library
            </h1>
            <Badge variant="neutral" className="gap-1 text-[10px]">
              <Lock className="h-3 w-3" />
              Read-only corpus
            </Badge>
          </div>
          <p className="text-xs text-[var(--text-secondary)]">
            Curated pilot corpus of arXiv machine learning and NLP papers indexed in local Qdrant.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
          <Badge variant="accent" className="gap-1.5">
            <Layers className="h-3 w-3" />
            {corpusStats?.total_papers ?? papers.length} papers
          </Badge>
          <Badge variant="neutral" className="gap-1.5">
            <Database className="h-3 w-3" />
            {corpusStats?.total_chunks !== null && corpusStats?.total_chunks !== undefined
              ? `${corpusStats.total_chunks.toLocaleString()} chunks (${
                  corpusStats.non_reference_chunks?.toLocaleString() ?? "—"
                } searchable)`
              : "Chunk counts unavailable (Qdrant offline)"}
          </Badge>
        </div>
      </div>

      {/* Search & Category Filters */}
      <Card>
        <CardContent className="p-3.5 space-y-3">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-[var(--text-secondary)]" />
            <input
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Search by paper title, author, arXiv ID, or abstract..."
              aria-label="Search paper library"
              className="h-9 w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] pl-9 pr-3 text-sm text-[var(--text-primary)] placeholder:text-[var(--text-secondary)] focus:border-[var(--accent)] focus:outline-none"
            />
          </div>

          {categories.length > 0 && (
            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                onClick={() => setSelectedCategory("all")}
                className={cn(
                  "rounded-full border px-2.5 py-1 text-xs font-medium transition-colors cursor-pointer",
                  selectedCategory === "all"
                    ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "border-[var(--border)] bg-[var(--bg)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                )}
              >
                All ({papers.length})
              </button>
              {categories.map(([cat, count]) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setSelectedCategory(cat)}
                  className={cn(
                    "rounded-full border px-2.5 py-1 font-mono text-[11px] transition-colors cursor-pointer",
                    selectedCategory === cat
                      ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "border-[var(--border)] bg-[var(--bg)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  )}
                >
                  {cat} ({count})
                </button>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Loading / Error / Empty / Paper List */}
      {loading && papers.length === 0 ? (
        <Card>
          <CardContent className="p-8 text-center text-sm text-[var(--text-secondary)]">
            Loading 30-paper corpus metadata...
          </CardContent>
        </Card>
      ) : error && papers.length === 0 ? (
        <Card className="border-[var(--status-danger-border)] bg-[var(--status-danger-bg)]">
          <CardContent className="p-5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 text-sm text-[var(--text-primary)]">
              <AlertTriangle className="h-4 w-4 text-[var(--status-danger)]" />
              <span>{error}</span>
            </div>
            <Button variant="outline" size="sm" onClick={onRetry}>
              <RefreshCw className="h-3.5 w-3.5" />
              Retry
            </Button>
          </CardContent>
        </Card>
      ) : filteredPapers.length === 0 ? (
        <Card>
          <CardContent className="p-8 text-center space-y-2">
            <BookOpen className="mx-auto h-6 w-6 text-[var(--text-secondary)]" />
            <div className="text-sm font-medium text-[var(--text-primary)]">
              No matching papers
            </div>
            <p className="text-xs text-[var(--text-secondary)]">
              Try clearing your search query or switching category filters.
            </p>
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-2.5">
          <div className="text-xs text-[var(--text-secondary)]">
            Showing {filteredPapers.length} of {papers.length} papers
          </div>

          {filteredPapers.map((paper) => {
            const isExpanded = expandedId === paper.arxiv_id;
            const dateStr = paper.published_date ? paper.published_date.slice(0, 10) : "";

            return (
              <Card key={paper.arxiv_id} className="overflow-hidden">
                <button
                  type="button"
                  onClick={() =>
                    setExpandedId((prev) => (prev === paper.arxiv_id ? null : paper.arxiv_id))
                  }
                  aria-expanded={isExpanded}
                  className="flex w-full items-start justify-between gap-3 p-4 text-left transition-colors hover:bg-[var(--surface-elevated)]/40 cursor-pointer"
                >
                  <div className="min-w-0 space-y-1.5">
                    <div className="text-sm font-medium leading-snug text-[var(--text-primary)]">
                      {formatPaperTitle(paper.title)}
                    </div>
                    <div className="text-xs text-[var(--text-secondary)]">
                      {paper.authors.length > 0 ? paper.authors.join(", ") : "Authors unavailable"}
                    </div>
                    <div className="flex flex-wrap items-center gap-2 pt-0.5 font-mono text-[11px] text-[var(--text-secondary)]">
                      <Badge variant="accent" className="font-mono text-[10px]">
                        arXiv:{paper.arxiv_id}
                        {paper.version}
                      </Badge>
                      <span>{paper.primary_category}</span>
                      {dateStr && (
                        <>
                          <span>·</span>
                          <span>{dateStr}</span>
                        </>
                      )}
                      {paper.indexed_chunks !== null && (
                        <>
                          <span>·</span>
                          <span>
                            {paper.indexed_chunks} chunks
                            {paper.non_reference_chunks !== null
                              ? ` (${paper.non_reference_chunks} body)`
                              : ""}
                          </span>
                        </>
                      )}
                    </div>
                  </div>

                  <div className="flex shrink-0 items-center gap-2 pt-0.5">
                    {isExpanded ? (
                      <ChevronDown className="h-4 w-4 text-[var(--text-secondary)]" />
                    ) : (
                      <ChevronRight className="h-4 w-4 text-[var(--text-secondary)]" />
                    )}
                  </div>
                </button>

                {isExpanded && (
                  <div className="border-t border-[var(--border)] bg-[var(--bg)]/50 p-4 space-y-3">
                    <div className="space-y-1">
                      <div className="text-[11px] font-medium text-[var(--text-secondary)]">
                        Abstract
                      </div>
                      <p className="text-xs leading-relaxed text-[var(--text-primary)]">
                        {paper.abstract}
                      </p>
                    </div>

                    <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        {paper.categories.map((cat) => (
                          <Badge key={cat} variant="neutral" className="font-mono text-[10px]">
                            {cat}
                          </Badge>
                        ))}
                        {paper.doi && (
                          <Badge variant="neutral" className="font-mono text-[10px]">
                            DOI: {paper.doi}
                          </Badge>
                        )}
                      </div>

                      {paper.pdf_url && (
                        <a
                          href={paper.pdf_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 text-xs font-medium text-[var(--accent)] hover:underline"
                        >
                          Open arXiv PDF
                          <ArrowUpRight className="h-3.5 w-3.5" />
                        </a>
                      )}
                    </div>
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
