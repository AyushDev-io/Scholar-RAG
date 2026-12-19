import { useCallback, useRef, useState } from "react";
import { BackendApiError, runQueryStream } from "@/services/apiClient";
import {
  loadQuerySettings,
  loadRecentQueries,
  saveQuerySettings,
  saveRecentQueries,
} from "@/services/storage";
import type {
  QueryResponse,
  QuerySettingsConfig,
  QueryStageId,
  RecentQueryEntry,
} from "@/types/api";

export interface QueryErrorState {
  code: string;
  message: string;
  detail?: string | null;
}

export function useResearchSession() {
  const [settings, setSettingsState] = useState<QuerySettingsConfig>(() => loadQuerySettings());
  const [recentQueries, setRecentQueries] = useState<RecentQueryEntry[]>(() => loadRecentQueries());
  const [activeQueryId, setActiveQueryId] = useState<string | null>(null);
  const [activeQuestion, setActiveQuestion] = useState<string>("");
  const [activeResult, setActiveResult] = useState<QueryResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [currentStage, setCurrentStage] = useState<QueryStageId | null>(null);
  const [completedStages, setCompletedStages] = useState<QueryStageId[]>([]);
  const [error, setError] = useState<QueryErrorState | null>(null);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);

  const updateSettings = useCallback((updater: Partial<QuerySettingsConfig>) => {
    setSettingsState((prev) => {
      const next = { ...prev, ...updater };
      saveQuerySettings(next);
      return next;
    });
  }, []);

  const resetSession = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsLoading(false);
    setCurrentStage(null);
    setCompletedStages([]);
    setError(null);
    setActiveQueryId(null);
    setActiveQuestion("");
    setActiveResult(null);
    setSelectedChunkId(null);
  }, []);

  const cancelActiveQuery = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsLoading(false);
    setCurrentStage(null);
    setCompletedStages([]);
  }, []);

  const clearRecentQueries = useCallback(() => {
    setRecentQueries([]);
    saveRecentQueries([]);
    setActiveQueryId(null);
  }, []);

  const selectRecentQuery = useCallback((entry: RecentQueryEntry) => {
    abortRef.current?.abort();
    abortRef.current = null;
    setIsLoading(false);
    setError(null);
    setCurrentStage(null);
    setCompletedStages([]);
    setActiveQueryId(entry.id);
    setActiveQuestion(entry.question);
    setActiveResult(entry.response);
    setSelectedChunkId(entry.response.retrieved_chunks[0]?.chunk_id ?? null);
  }, []);

  const submitQuery = useCallback(
    async (rawQuestion: string): Promise<boolean> => {
      const question = rawQuestion.trim();
      if (!question) return false;

      abortRef.current?.abort();
      const controller = new AbortController();
      abortRef.current = controller;

      setActiveQuestion(question);
      setActiveResult(null);
      setActiveQueryId(null);
      setSelectedChunkId(null);
      setError(null);
      setIsLoading(true);
      setCurrentStage("understanding_question");
      setCompletedStages([]);

      try {
        const response = await runQueryStream(
          {
            question,
            top_k: settings.top_k,
            enable_rerank: settings.enable_rerank,
            max_context_tokens: settings.max_context_tokens,
          },
          {
            signal: controller.signal,
            onStage: (stage) => {
              setCurrentStage((prevStage) => {
                if (prevStage && prevStage !== stage) {
                  setCompletedStages((done) =>
                    done.includes(prevStage) ? done : [...done, prevStage]
                  );
                }
                return stage;
              });
            },
          }
        );

        const entryId = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
        const entry: RecentQueryEntry = {
          id: entryId,
          question,
          timestamp: new Date().toISOString(),
          abstained: response.abstained,
          response,
        };

        setActiveResult(response);
        setActiveQueryId(entryId);
        setSelectedChunkId(response.retrieved_chunks[0]?.chunk_id ?? null);
        setCompletedStages([
          "understanding_question",
          "retrieving_research",
          "preparing_evidence",
          "generating_response",
          "validating_citations",
        ]);
        setCurrentStage(null);

        setRecentQueries((prev) => {
          const filtered = prev.filter(
            (item) => item.question.toLowerCase() !== question.toLowerCase()
          );
          const updated = [entry, ...filtered].slice(0, 12);
          saveRecentQueries(updated);
          return updated;
        });

        return true;
      } catch (err) {
        if (err instanceof DOMException && err.name === "AbortError") {
          return false;
        }
        if (err instanceof BackendApiError) {
          setError({
            code: err.code,
            message: err.message,
            detail: err.detail,
          });
        } else {
          setError({
            code: "unexpected_error",
            message: err instanceof Error ? err.message : "Query execution failed.",
          });
        }
        return false;
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
        setIsLoading(false);
      }
    },
    [settings]
  );

  return {
    settings,
    updateSettings,
    recentQueries,
    activeQueryId,
    activeQuestion,
    activeResult,
    isLoading,
    currentStage,
    completedStages,
    error,
    selectedChunkId,
    setSelectedChunkId,
    submitQuery,
    cancelActiveQuery,
    selectRecentQuery,
    clearRecentQueries,
    resetSession,
  };
}
