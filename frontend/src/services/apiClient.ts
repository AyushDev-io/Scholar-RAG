import type {
  ApiErrorPayload,
  HealthResponse,
  OverviewResponse,
  PapersResponse,
  QueryRequest,
  QueryResponse,
  QueryStageId,
  SettingsResponse,
} from "@/types/api";

export class BackendApiError extends Error {
  code: string;
  status: number;
  detail?: string | null;

  constructor(payload: ApiErrorPayload, status = 500) {
    super(payload.message);
    this.name = "BackendApiError";
    this.code = payload.code;
    this.status = status;
    this.detail = payload.detail;
  }
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (err) {
    throw new BackendApiError(
      {
        code: "backend_unreachable",
        message: "Cannot reach the ScholarRAG Python API server.",
        detail: err instanceof Error ? err.message : String(err),
      },
      0
    );
  }

  if (!response.ok) {
    let payload: ApiErrorPayload;
    try {
      payload = (await response.json()) as ApiErrorPayload;
    } catch {
      payload = {
        code: "http_error",
        message: `Backend returned HTTP ${response.status}`,
      };
    }
    throw new BackendApiError(payload, response.status);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return fetchJson<HealthResponse>("/api/health");
}

export function fetchSettings(): Promise<SettingsResponse> {
  return fetchJson<SettingsResponse>("/api/settings");
}

export function fetchPapers(): Promise<PapersResponse> {
  return fetchJson<PapersResponse>("/api/papers");
}

export function fetchOverview(): Promise<OverviewResponse> {
  return fetchJson<OverviewResponse>("/api/overview");
}

export interface StreamCallbacks {
  onStage?: (stage: QueryStageId, label: string) => void;
  signal?: AbortSignal;
}

export async function runQueryStream(
  req: QueryRequest,
  callbacks: StreamCallbacks = {}
): Promise<QueryResponse> {
  let response: Response;
  try {
    response = await fetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
      signal: callbacks.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw err;
    }
    throw new BackendApiError(
      {
        code: "backend_unreachable",
        message: "Cannot reach the ScholarRAG Python API server.",
        detail: err instanceof Error ? err.message : String(err),
      },
      0
    );
  }

  if (!response.ok && !response.headers.get("content-type")?.includes("text/event-stream")) {
    let payload: ApiErrorPayload;
    try {
      payload = (await response.json()) as ApiErrorPayload;
    } catch {
      payload = {
        code: "http_error",
        message: `Backend returned HTTP ${response.status}`,
      };
    }
    throw new BackendApiError(payload, response.status);
  }

  const reader = response.body?.getReader();
  if (!reader) {
    throw new BackendApiError({
      code: "stream_error",
      message: "Streaming response body is unavailable.",
    });
  }

  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: QueryResponse | null = null;

  const processBlock = (block: string) => {
    const lines = block.split("\n");
    let eventName = "message";
    const dataLines: string[] = [];

    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    const parsed = JSON.parse(dataLines.join("\n"));

    if (eventName === "stage") {
      callbacks.onStage?.(parsed.stage as QueryStageId, String(parsed.label || parsed.stage));
    } else if (eventName === "result") {
      finalResult = parsed as QueryResponse;
    } else if (eventName === "error") {
      throw new BackendApiError(parsed as ApiErrorPayload, response.status || 500);
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

    let separatorIdx = buffer.indexOf("\n\n");
    while (separatorIdx !== -1) {
      const block = buffer.slice(0, separatorIdx);
      buffer = buffer.slice(separatorIdx + 2);
      if (block.trim()) {
        processBlock(block);
      }
      separatorIdx = buffer.indexOf("\n\n");
    }
  }

  if (buffer.trim()) {
    processBlock(buffer);
  }

  if (!finalResult) {
    throw new BackendApiError({
      code: "stream_incomplete",
      message: "Query stream ended before returning a result.",
    });
  }

  return finalResult;
}
