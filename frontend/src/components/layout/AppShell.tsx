import { useState } from "react";
import { Sheet, SheetContent } from "@/components/ui/sheet";
import { cn } from "@/lib/utils";
import { EvidencePanel } from "@/components/layout/EvidencePanel";
import { Sidebar } from "@/components/layout/Sidebar";
import { TopBar } from "@/components/layout/TopBar";
import type {
  AppRoute,
  CorpusStats,
  HealthResponse,
  QueryResponse,
  RecentQueryEntry,
  ThemeMode,
} from "@/types/api";

interface AppShellProps {
  activeRoute: AppRoute;
  onNavigate: (route: AppRoute) => void;
  onNewQuery: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  recentQueries: RecentQueryEntry[];
  activeQueryId: string | null;
  onSelectRecentQuery: (entry: RecentQueryEntry) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  onRefreshHealth: () => void;
  corpusStats: CorpusStats | null;
  queryResult: QueryResponse | null;
  selectedChunkId: string | null;
  onSelectChunk: (chunkId: string) => void;
  evidenceOpen: boolean;
  onEvidenceOpenChange: (open: boolean) => void;
  mobileEvidenceOpen: boolean;
  onMobileEvidenceOpenChange: (open: boolean) => void;
  children: React.ReactNode;
}

export function AppShell({
  activeRoute,
  onNavigate,
  onNewQuery,
  theme,
  onToggleTheme,
  recentQueries,
  activeQueryId,
  onSelectRecentQuery,
  health,
  healthLoading,
  healthError,
  onRefreshHealth,
  corpusStats,
  queryResult,
  selectedChunkId,
  onSelectChunk,
  evidenceOpen,
  onEvidenceOpenChange,
  mobileEvidenceOpen,
  onMobileEvidenceOpenChange,
  children,
}: AppShellProps) {
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const handleMobileNavigate = (route: AppRoute) => {
    onNavigate(route);
    setMobileSidebarOpen(false);
  };

  const handleMobileNewQuery = () => {
    onNewQuery();
    setMobileSidebarOpen(false);
  };

  const handleMobileSelectRecent = (entry: RecentQueryEntry) => {
    onSelectRecentQuery(entry);
    setMobileSidebarOpen(false);
  };

  return (
    <div className="flex h-screen w-full overflow-hidden bg-[var(--bg)] text-[var(--text-primary)]">
      {/* Desktop left sidebar (~240px) */}
      <div
        className={cn(
          "hidden lg:block shrink-0 border-r border-[var(--border)] transition-[width] duration-200 overflow-hidden",
          sidebarOpen ? "w-[240px]" : "w-0 border-r-0"
        )}
      >
        {sidebarOpen && (
          <Sidebar
            activeRoute={activeRoute}
            onNavigate={onNavigate}
            onNewQuery={onNewQuery}
            theme={theme}
            onToggleTheme={onToggleTheme}
            recentQueries={recentQueries}
            activeQueryId={activeQueryId}
            onSelectRecentQuery={onSelectRecentQuery}
            health={health}
            corpusStats={corpusStats}
          />
        )}
      </div>

      {/* Tablet / Mobile left navigation drawer */}
      <Sheet open={mobileSidebarOpen} onOpenChange={setMobileSidebarOpen}>
        <SheetContent side="left" title="Navigation">
          <Sidebar
            activeRoute={activeRoute}
            onNavigate={handleMobileNavigate}
            onNewQuery={handleMobileNewQuery}
            theme={theme}
            onToggleTheme={onToggleTheme}
            recentQueries={recentQueries}
            activeQueryId={activeQueryId}
            onSelectRecentQuery={handleMobileSelectRecent}
            health={health}
            corpusStats={corpusStats}
          />
        </SheetContent>
      </Sheet>

      {/* Center workspace */}
      <div className="flex flex-1 flex-col min-w-0">
        <TopBar
          activeRoute={activeRoute}
          onNavigateHome={() => onNavigate("home")}
          sidebarOpen={sidebarOpen}
          onToggleSidebar={() => setSidebarOpen((prev) => !prev)}
          onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
          evidenceOpen={evidenceOpen}
          onToggleEvidence={() => onEvidenceOpenChange(!evidenceOpen)}
          onOpenMobileEvidence={() => onMobileEvidenceOpenChange(true)}
          theme={theme}
          onToggleTheme={onToggleTheme}
          health={health}
          healthLoading={healthLoading}
          healthError={healthError}
          onRefreshHealth={onRefreshHealth}
        />

        <main className="flex-1 overflow-y-auto px-4 py-6 sm:px-6 lg:px-8">
          <div className="mx-auto max-w-4xl h-full">{children}</div>
        </main>
      </div>

      {/* Desktop right evidence panel (~340px) */}
      <div
        className={cn(
          "hidden xl:block shrink-0 border-l border-[var(--border)] transition-[width] duration-200 overflow-hidden",
          evidenceOpen ? "w-[340px]" : "w-0 border-l-0"
        )}
      >
        {evidenceOpen && (
          <EvidencePanel
            queryResult={queryResult}
            selectedChunkId={selectedChunkId}
            onSelectChunk={onSelectChunk}
            onCollapse={() => onEvidenceOpenChange(false)}
            onOpenInspector={() => onNavigate("inspector")}
          />
        )}
      </div>

      {/* Tablet / Mobile evidence drawer */}
      <Sheet open={mobileEvidenceOpen} onOpenChange={onMobileEvidenceOpenChange}>
        <SheetContent side="right" title="Evidence Explorer">
          <EvidencePanel
            queryResult={queryResult}
            selectedChunkId={selectedChunkId}
            onSelectChunk={onSelectChunk}
            onOpenInspector={() => {
              onNavigate("inspector");
              onMobileEvidenceOpenChange(false);
            }}
          />
        </SheetContent>
      </Sheet>
    </div>
  );
}
