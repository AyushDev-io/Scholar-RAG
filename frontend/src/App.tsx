import { useCallback, useEffect, useState } from "react";
import { RetrievalInspector } from "@/components/inspector/RetrievalInspector";
import { AppShell } from "@/components/layout/AppShell";
import { PaperLibrary } from "@/components/library/PaperLibrary";
import { SystemOverview } from "@/components/overview/SystemOverview";
import { AnswerWorkspace } from "@/components/query/AnswerWorkspace";
import { HomeLanding } from "@/components/query/HomeLanding";
import { SettingsView } from "@/components/settings/SettingsView";
import { TooltipProvider } from "@/components/ui/tooltip";
import { useHealth } from "@/hooks/useHealth";
import { useResearchSession } from "@/hooks/useResearchSession";
import { useTheme } from "@/hooks/useTheme";
import {
  BackendApiError,
  fetchOverview,
  fetchPapers,
  fetchSettings,
} from "@/services/apiClient";
import type {
  AppRoute,
  OverviewResponse,
  PapersResponse,
  SettingsResponse,
} from "@/types/api";

export function App() {
  const { theme, setTheme, toggleTheme } = useTheme();
  const health = useHealth();
  const session = useResearchSession();

  const [activeRoute, setActiveRoute] = useState<AppRoute>("home");
  const [papersData, setPapersData] = useState<PapersResponse | null>(null);
  const [papersLoading, setPapersLoading] = useState(true);
  const [papersError, setPapersError] = useState<string | null>(null);

  const [overviewData, setOverviewData] = useState<OverviewResponse | null>(null);
  const [overviewLoading, setOverviewLoading] = useState(true);
  const [overviewError, setOverviewError] = useState<string | null>(null);

  const [backendSettings, setBackendSettings] = useState<SettingsResponse | null>(null);

  const [draftQuestion, setDraftQuestion] = useState("");
  const [followUpDraft, setFollowUpDraft] = useState("");
  const [evidenceOpen, setEvidenceOpen] = useState(true);
  const [mobileEvidenceOpen, setMobileEvidenceOpen] = useState(false);

  const loadPapers = useCallback(async () => {
    setPapersLoading(true);
    try {
      const res = await fetchPapers();
      setPapersData(res);
      setPapersError(null);
    } catch (err) {
      setPapersError(
        err instanceof BackendApiError ? err.message : "Failed to load paper library."
      );
    } finally {
      setPapersLoading(false);
    }
  }, []);

  const loadOverview = useCallback(async () => {
    setOverviewLoading(true);
    try {
      const res = await fetchOverview();
      setOverviewData(res);
      setOverviewError(null);
    } catch (err) {
      setOverviewError(
        err instanceof BackendApiError ? err.message : "Failed to load system overview."
      );
    } finally {
      setOverviewLoading(false);
    }
  }, []);

  const { updateSettings } = session;

  useEffect(() => {
    void loadPapers();
    void loadOverview();
    void fetchSettings()
      .then((res) => {
        setBackendSettings(res);
        if (res.reranker.available === false) {
          updateSettings({ enable_rerank: false });
        }
      })
      .catch(() => {});
  }, [loadPapers, loadOverview, updateSettings]);

  const handleSubmitFromHome = (question: string) => {
    const trimmed = question.trim();
    if (!trimmed) return;
    setActiveRoute("answer");
    setFollowUpDraft("");
    void session.submitQuery(trimmed);
  };

  const handleSubmitFollowUp = (question: string) => {
    const trimmed = question.trim();
    if (!trimmed) return;
    setFollowUpDraft("");
    setActiveRoute("answer");
    void session.submitQuery(trimmed);
  };

  const handleNewQuery = () => {
    session.resetSession();
    setDraftQuestion("");
    setFollowUpDraft("");
    setActiveRoute("home");
  };

  const handleSelectRecent = (entry: (typeof session.recentQueries)[number]) => {
    session.selectRecentQuery(entry);
    setActiveRoute("answer");
  };

  const handleSelectChunk = (chunkId: string) => {
    session.setSelectedChunkId(chunkId);
    if (window.innerWidth < 1280) {
      setMobileEvidenceOpen(true);
    } else {
      setEvidenceOpen(true);
    }
  };

  return (
    <TooltipProvider delayDuration={200}>
      <AppShell
        activeRoute={activeRoute}
        onNavigate={setActiveRoute}
        onNewQuery={handleNewQuery}
        theme={theme}
        onToggleTheme={toggleTheme}
        recentQueries={session.recentQueries}
        activeQueryId={session.activeQueryId}
        onSelectRecentQuery={handleSelectRecent}
        health={health.data}
        healthLoading={health.loading}
        healthError={health.error}
        onRefreshHealth={() => void health.refresh()}
        corpusStats={papersData?.corpus_stats ?? null}
        queryResult={session.activeResult}
        selectedChunkId={session.selectedChunkId}
        onSelectChunk={handleSelectChunk}
        evidenceOpen={evidenceOpen}
        onEvidenceOpenChange={setEvidenceOpen}
        mobileEvidenceOpen={mobileEvidenceOpen}
        onMobileEvidenceOpenChange={setMobileEvidenceOpen}
      >
        {activeRoute === "home" && (
          <HomeLanding
            draftQuestion={draftQuestion}
            onDraftChange={setDraftQuestion}
            onSubmitQuestion={handleSubmitFromHome}
            isLoading={session.isLoading}
            settings={session.settings}
            onUpdateSettings={session.updateSettings}
            corpusStats={papersData?.corpus_stats ?? null}
            suggestedQuestions={overviewData?.suggested_questions ?? []}
          />
        )}

        {activeRoute === "answer" && (
          <AnswerWorkspace
            activeQuestion={session.activeQuestion}
            result={session.activeResult}
            isLoading={session.isLoading}
            currentStage={session.currentStage}
            completedStages={session.completedStages}
            error={session.error}
            selectedChunkId={session.selectedChunkId}
            onSelectChunk={handleSelectChunk}
            onRetry={() => {
              if (session.activeQuestion) {
                void session.submitQuery(session.activeQuestion);
              }
            }}
            onOpenInspector={() => setActiveRoute("inspector")}
            onOpenEvidenceDrawer={() => setMobileEvidenceOpen(true)}
            followUpDraft={followUpDraft}
            onFollowUpChange={setFollowUpDraft}
            onSubmitFollowUp={handleSubmitFollowUp}
            onCancel={session.cancelActiveQuery}
            settings={session.settings}
            onUpdateSettings={session.updateSettings}
          />
        )}

        {activeRoute === "inspector" && (
          <RetrievalInspector
            queryResult={session.activeResult}
            onBackToAnswer={() => setActiveRoute("answer")}
            onGoHome={() => setActiveRoute("home")}
            onFocusChunkInEvidence={handleSelectChunk}
          />
        )}

        {activeRoute === "library" && (
          <PaperLibrary
            papers={papersData?.papers ?? []}
            corpusStats={papersData?.corpus_stats ?? null}
            loading={papersLoading}
            error={papersError}
            onRetry={() => void loadPapers()}
          />
        )}

        {activeRoute === "overview" && (
          <SystemOverview
            overview={overviewData}
            loading={overviewLoading}
            error={overviewError}
            onRetry={() => void loadOverview()}
          />
        )}

        {activeRoute === "settings" && (
          <SettingsView
            theme={theme}
            onSetTheme={setTheme}
            querySettings={session.settings}
            onUpdateQuerySettings={session.updateSettings}
            backendSettings={backendSettings}
            health={health.data}
            recentQueriesCount={session.recentQueries.length}
            onClearRecentQueries={session.clearRecentQueries}
          />
        )}
      </AppShell>
    </TooltipProvider>
  );
}

export default App;
