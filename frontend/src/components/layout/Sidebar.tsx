import {
  Activity,
  BookOpen,
  ChevronDown,
  ChevronRight,
  Clock,
  Layers,
  Moon,
  Plus,
  Settings,
  SlidersHorizontal,
  Sun,
} from "lucide-react";
import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import type { AppRoute, CorpusStats, HealthResponse, RecentQueryEntry, ThemeMode } from "@/types/api";

interface SidebarProps {
  activeRoute: AppRoute;
  onNavigate: (route: AppRoute) => void;
  onNewQuery: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  recentQueries: RecentQueryEntry[];
  activeQueryId: string | null;
  onSelectRecentQuery: (entry: RecentQueryEntry) => void;
  health: HealthResponse | null;
  corpusStats: CorpusStats | null;
}

export function Sidebar({
  activeRoute,
  onNavigate,
  onNewQuery,
  theme,
  onToggleTheme,
  recentQueries,
  activeQueryId,
  onSelectRecentQuery,
  health,
  corpusStats,
}: SidebarProps) {
  const [recentOpen, setRecentOpen] = useState(true);

  const paperCount = corpusStats?.total_papers ?? 30;
  const chunkCount = corpusStats?.total_chunks ?? health?.qdrant.points_count ?? 1924;
  const isHealthy = health?.status === "ok";

  return (
    <aside
      aria-label="Primary navigation"
      className="flex h-full w-full flex-col bg-[var(--surface)] text-[var(--text-primary)] select-none"
    >
      {/* Brand header */}
      <div className="flex items-center gap-2.5 border-b border-[var(--border)] px-4 py-3.5">
        <div
          className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--accent)]/30 bg-[var(--accent-soft)] text-[var(--accent)]"
          aria-hidden="true"
        >
          <BookOpen className="h-4 w-4" />
        </div>
        <div className="min-w-0">
          <div className="truncate text-sm font-semibold tracking-tight text-[var(--text-primary)]">
            ScholarRAG
          </div>
          <div className="truncate text-[11px] text-[var(--text-secondary)]">
            Research Intelligence
          </div>
        </div>
      </div>

      {/* Primary CTA */}
      <div className="px-3 pt-3 pb-2">
        <Button
          onClick={onNewQuery}
          className="w-full justify-start gap-2 font-medium"
          size="default"
        >
          <Plus className="h-4 w-4" />
          New research query
        </Button>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto px-2.5 py-1.5 space-y-1">
        {/* Recent Queries collapsible group */}
        <div>
          <button
            type="button"
            onClick={() => setRecentOpen((prev) => !prev)}
            className="flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-xs font-medium text-[var(--text-secondary)] transition-colors hover:bg-[var(--surface-elevated)] hover:text-[var(--text-primary)] cursor-pointer"
            aria-expanded={recentOpen}
          >
            <span className="flex items-center gap-2.5">
              <Clock className="h-3.5 w-3.5 shrink-0" />
              Recent queries
            </span>
            <span className="flex items-center gap-1.5">
              {recentQueries.length > 0 && (
                <span className="font-mono text-[10px] text-[var(--text-secondary)]">
                  {recentQueries.length}
                </span>
              )}
              {recentOpen ? (
                <ChevronDown className="h-3.5 w-3.5" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5" />
              )}
            </span>
          </button>

          {recentOpen && (
            <div className="mt-0.5 space-y-0.5 pl-2">
              {recentQueries.length === 0 ? (
                <p className="px-3 py-1.5 text-[11px] text-[var(--text-secondary)]">
                  No recent queries yet
                </p>
              ) : (
                recentQueries.slice(0, 8).map((entry) => {
                  const isActive =
                    activeRoute === "answer" && activeQueryId === entry.id;
                  return (
                    <button
                      key={entry.id}
                      type="button"
                      onClick={() => onSelectRecentQuery(entry)}
                      className={cn(
                        "flex w-full items-center gap-2 rounded-md px-2.5 py-1.5 text-left text-xs transition-colors cursor-pointer",
                        isActive
                          ? "bg-[var(--accent-soft)] text-[var(--accent)] font-medium"
                          : "text-[var(--text-secondary)] hover:bg-[var(--surface-elevated)] hover:text-[var(--text-primary)]"
                      )}
                      title={entry.question}
                    >
                      <span className="truncate">{entry.question}</span>
                    </button>
                  );
                })
              )}
            </div>
          )}
        </div>

        <NavItem
          icon={SlidersHorizontal}
          label="Retrieval inspector"
          active={activeRoute === "inspector"}
          onClick={() => onNavigate("inspector")}
        />
        <NavItem
          icon={Layers}
          label="Paper library"
          active={activeRoute === "library"}
          onClick={() => onNavigate("library")}
        />
        <NavItem
          icon={Activity}
          label="System overview"
          active={activeRoute === "overview"}
          onClick={() => onNavigate("overview")}
        />
        <NavItem
          icon={Settings}
          label="Settings"
          active={activeRoute === "settings"}
          onClick={() => onNavigate("settings")}
        />
      </nav>

      {/* Theme toggle + Corpus summary */}
      <div className="border-t border-[var(--border)] p-3 space-y-3">
        <div className="flex items-center justify-between rounded-lg px-2 py-1.5">
          <span className="flex items-center gap-2 text-xs font-medium text-[var(--text-secondary)]">
            {theme === "dark" ? (
              <Moon className="h-3.5 w-3.5 text-[var(--accent)]" />
            ) : (
              <Sun className="h-3.5 w-3.5 text-[var(--accent)]" />
            )}
            Theme
          </span>
          <div className="flex items-center gap-2">
            <span className="text-[11px] capitalize text-[var(--text-secondary)]">
              {theme}
            </span>
            <Switch
              checked={theme === "dark"}
              onCheckedChange={onToggleTheme}
              aria-label="Toggle color theme"
            />
          </div>
        </div>

        <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)]/60 p-3 space-y-2">
          <div className="text-xs font-medium text-[var(--text-primary)]">
            About ScholarRAG
          </div>
          <p className="text-[11px] leading-relaxed text-[var(--text-secondary)]">
            Offline-first Hybrid RAG assistant for grounded research over arXiv papers.
          </p>
          <div className="flex items-center justify-between pt-0.5">
            <Badge variant={isHealthy ? "success" : "neutral"} className="font-mono text-[10px]">
              <span
                className={cn(
                  "h-1.5 w-1.5 rounded-full",
                  isHealthy ? "bg-[var(--status-success)]" : "bg-[var(--text-secondary)]"
                )}
              />
              {paperCount} Papers · {chunkCount.toLocaleString()} Chunks
            </Badge>
          </div>
        </div>
      </div>
    </aside>
  );
}

function NavItem({
  icon: Icon,
  label,
  active,
  onClick,
}: {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  active: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-current={active ? "page" : undefined}
      className={cn(
        "flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-xs font-medium transition-colors cursor-pointer",
        active
          ? "bg-[var(--accent-soft)] text-[var(--accent)]"
          : "text-[var(--text-secondary)] hover:bg-[var(--surface-elevated)] hover:text-[var(--text-primary)]"
      )}
    >
      <Icon className="h-3.5 w-3.5 shrink-0" />
      <span className="truncate">{label}</span>
    </button>
  );
}
