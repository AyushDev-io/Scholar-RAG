import {
  ChevronRight,
  Home,
  Menu,
  Moon,
  PanelLeft,
  PanelRight,
  RefreshCw,
  Sun,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type { AppRoute, HealthResponse, ThemeMode } from "@/types/api";

const ROUTE_TITLES: Record<AppRoute, string> = {
  home: "New Research Query",
  answer: "Research Assistant",
  inspector: "Retrieval Inspector",
  library: "Paper Library",
  overview: "System Overview",
  settings: "Settings",
};

interface TopBarProps {
  activeRoute: AppRoute;
  onNavigateHome: () => void;
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  onOpenMobileSidebar: () => void;
  evidenceOpen: boolean;
  onToggleEvidence: () => void;
  onOpenMobileEvidence: () => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  onRefreshHealth: () => void;
}

export function TopBar({
  activeRoute,
  onNavigateHome,
  sidebarOpen,
  onToggleSidebar,
  onOpenMobileSidebar,
  evidenceOpen,
  onToggleEvidence,
  onOpenMobileEvidence,
  theme,
  onToggleTheme,
  health,
  healthLoading,
  healthError,
  onRefreshHealth,
}: TopBarProps) {
  const isOk = health?.status === "ok";
  const badgeVariant = healthError ? "danger" : isOk ? "success" : health ? "warning" : "neutral";
  const statusLabel = healthLoading
    ? "Checking services"
    : healthError
      ? "API offline"
      : isOk
        ? "System ready"
        : "Degraded";

  return (
    <header className="flex h-13 shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--surface)]/80 px-3 sm:px-4 backdrop-blur-xs">
      <div className="flex items-center gap-2 min-w-0">
        {/* Mobile/Tablet drawer trigger */}
        <Button
          variant="ghost"
          size="icon"
          onClick={onOpenMobileSidebar}
          className="lg:hidden"
          aria-label="Open navigation drawer"
        >
          <Menu className="h-4 w-4" />
        </Button>

        {/* Desktop sidebar collapse toggle */}
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggleSidebar}
          className="hidden lg:inline-flex"
          aria-label={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
          title={sidebarOpen ? "Collapse sidebar" : "Expand sidebar"}
        >
          <PanelLeft className="h-4 w-4" />
        </Button>

        {/* Breadcrumb */}
        <nav aria-label="Breadcrumb" className="flex items-center gap-1.5 text-xs min-w-0">
          <button
            type="button"
            onClick={onNavigateHome}
            className="flex items-center gap-1 rounded px-1.5 py-1 text-[var(--text-secondary)] hover:bg-[var(--surface-elevated)] hover:text-[var(--text-primary)] cursor-pointer"
            aria-label="Go to home"
          >
            <Home className="h-3.5 w-3.5" />
          </button>
          <ChevronRight className="h-3.5 w-3.5 shrink-0 text-[var(--text-secondary)]" />
          <span className="truncate font-medium text-[var(--text-primary)]">
            {ROUTE_TITLES[activeRoute]}
          </span>
        </nav>
      </div>

      {/* Right actions */}
      <div className="flex items-center gap-2">
        <Tooltip>
          <TooltipTrigger asChild>
            <button
              type="button"
              onClick={onRefreshHealth}
              className="cursor-pointer rounded-full focus-visible:outline-2"
              aria-label="Refresh backend health status"
            >
              <Badge variant={badgeVariant} className="gap-1.5 px-2.5 py-1">
                <span
                  className={cn(
                    "h-1.5 w-1.5 rounded-full",
                    healthLoading
                      ? "bg-[var(--text-secondary)] animate-pulse"
                      : healthError
                        ? "bg-[var(--status-danger)]"
                        : isOk
                          ? "bg-[var(--status-success)]"
                          : "bg-[var(--status-warning)]"
                  )}
                />
                <span className="hidden sm:inline">{statusLabel}</span>
                <RefreshCw className={cn("h-3 w-3 opacity-60", healthLoading && "animate-spin")} />
              </Badge>
            </button>
          </TooltipTrigger>
          <TooltipContent side="bottom" align="end">
            {health ? (
              <div className="space-y-1 text-xs">
                <div>
                  <span className="font-medium">Ollama:</span> {health.ollama.message}
                </div>
                <div>
                  <span className="font-medium">Qdrant:</span> {health.qdrant.message}
                </div>
              </div>
            ) : (
              <span>{healthError || "Checking backend status..."}</span>
            )}
          </TooltipContent>
        </Tooltip>

        <Button
          variant="ghost"
          size="icon"
          onClick={onToggleTheme}
          aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
          title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
        >
          {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
        </Button>

        {/* Desktop evidence panel toggle */}
        <Button
          variant="ghost"
          size="icon"
          onClick={onToggleEvidence}
          className="hidden xl:inline-flex"
          aria-label={evidenceOpen ? "Collapse evidence panel" : "Expand evidence panel"}
          title={evidenceOpen ? "Collapse evidence panel" : "Expand evidence panel"}
        >
          <PanelRight className="h-4 w-4" />
        </Button>

        {/* Mobile/Tablet evidence drawer trigger */}
        <Button
          variant="outline"
          size="sm"
          onClick={onOpenMobileEvidence}
          className="xl:hidden gap-1.5 text-xs"
          aria-label="Open evidence drawer"
        >
          <PanelRight className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Evidence</span>
        </Button>
      </div>
    </header>
  );
}
