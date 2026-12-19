import { useCallback, useEffect, useState } from "react";
import { BackendApiError, fetchHealth } from "@/services/apiClient";
import type { HealthResponse } from "@/types/api";

export interface HealthState {
  data: HealthResponse | null;
  loading: boolean;
  error: string | null;
  refresh: () => Promise<void>;
}

export function useHealth(pollIntervalMs = 30000): HealthState {
  const [data, setData] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const result = await fetchHealth();
      setData(result);
      setError(null);
    } catch (err) {
      setData(null);
      if (err instanceof BackendApiError) {
        setError(err.message);
      } else {
        setError("Health check failed");
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => {
      void refresh();
    }, pollIntervalMs);
    return () => window.clearInterval(timer);
  }, [pollIntervalMs, refresh]);

  return { data, loading, error, refresh };
}
