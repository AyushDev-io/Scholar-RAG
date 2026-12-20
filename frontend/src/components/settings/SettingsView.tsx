import {
  BookOpen,
  Cpu,
  Database,
  Info,
  Moon,
  RotateCcw,
  Sliders,
  Sun,
  Trash2,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { cn } from "@/lib/utils";
import { DEFAULT_QUERY_SETTINGS } from "@/services/storage";
import type {
  HealthResponse,
  QuerySettingsConfig,
  SettingsResponse,
  ThemeMode,
} from "@/types/api";

interface SettingsViewProps {
  theme: ThemeMode;
  onSetTheme: (theme: ThemeMode) => void;
  querySettings: QuerySettingsConfig;
  onUpdateQuerySettings: (patch: Partial<QuerySettingsConfig>) => void;
  backendSettings: SettingsResponse | null;
  health: HealthResponse | null;
  recentQueriesCount: number;
  onClearRecentQueries: () => void;
}

export function SettingsView({
  theme,
  onSetTheme,
  querySettings,
  onUpdateQuerySettings,
  backendSettings,
  health,
  recentQueriesCount,
  onClearRecentQueries,
}: SettingsViewProps) {
  const handleResetDefaults = () => {
    onUpdateQuerySettings(DEFAULT_QUERY_SETTINGS);
  };

  const rerankAvailable = backendSettings?.reranker.available ?? true;
  const providerRaw = (backendSettings?.llm.provider ?? "ollama").toLowerCase();
  const providerLabel =
    providerRaw === "groq"
      ? "Groq"
      : providerRaw === "gemini"
        ? "Gemini"
        : providerRaw === "openai_compatible"
          ? "OpenAI-Compatible"
          : "Ollama";

  return (
    <div className="space-y-5 pb-8">
      <div className="space-y-1">
        <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
          Settings
        </h1>
        <p className="text-xs text-[var(--text-secondary)]">
          Configure appearance, supported backend retrieval parameters, and inspect runtime model
          settings.
        </p>
      </div>

      {/* Theme Selection */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            {theme === "dark" ? (
              <Moon className="h-4 w-4 text-[var(--accent)]" />
            ) : (
              <Sun className="h-4 w-4 text-[var(--accent)]" />
            )}
            Appearance
          </CardTitle>
        </CardHeader>
        <CardContent className="pt-2 flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-0.5">
            <div className="text-sm font-medium text-[var(--text-primary)]">Color theme</div>
            <p className="text-xs text-[var(--text-secondary)]">
              Persisted automatically in local browser storage.
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--bg)] p-1">
            <button
              type="button"
              onClick={() => onSetTheme("dark")}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer",
                theme === "dark"
                  ? "bg-[var(--accent)] text-[var(--accent-foreground)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              )}
            >
              <Moon className="h-3.5 w-3.5" />
              Dark
            </button>
            <button
              type="button"
              onClick={() => onSetTheme("light")}
              className={cn(
                "inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer",
                theme === "light"
                  ? "bg-[var(--accent)] text-[var(--accent-foreground)]"
                  : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
              )}
            >
              <Sun className="h-3.5 w-3.5" />
              Light
            </button>
          </div>
        </CardContent>
      </Card>

      {/* Supported Retrieval Configuration */}
      <Card>
        <CardHeader className="pb-2 border-b border-[var(--border)]/70">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="flex items-center gap-2">
              <Sliders className="h-4 w-4 text-[var(--accent)]" />
              Retrieval Configuration
            </CardTitle>
            <Button variant="ghost" size="sm" onClick={handleResetDefaults}>
              <RotateCcw className="h-3.5 w-3.5" />
              Reset defaults
            </Button>
          </div>
        </CardHeader>
        <CardContent className="pt-4 space-y-5">
          {/* Top-K */}
          <div className="space-y-2">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-sm font-medium text-[var(--text-primary)]">
                  Retrieved passages (Top-K)
                </div>
                <p className="text-xs text-[var(--text-secondary)]">
                  Number of fused Hybrid RRF chunks passed downstream (supported range: 3–20).
                </p>
              </div>
              <Badge variant="accent" className="font-mono text-xs">
                {querySettings.top_k}
              </Badge>
            </div>
            <Slider
              min={3}
              max={20}
              step={1}
              value={[querySettings.top_k]}
              onValueChange={([val]) => onUpdateQuerySettings({ top_k: val })}
              aria-label="Retrieved passages Top-K"
            />
          </div>

          {/* Cross-Encoder Toggle */}
          <div className="flex items-start justify-between gap-4 border-t border-[var(--border)]/60 pt-4">
            <div className="space-y-0.5">
              <div className="flex flex-wrap items-center gap-2 text-sm font-medium text-[var(--text-primary)]">
                <span>Cross-Encoder Reranker</span>
                {!rerankAvailable && (
                  <Badge variant="neutral" className="text-[10px]">
                    Local PyTorch runtime only
                  </Badge>
                )}
              </div>
              <p className="text-xs text-[var(--text-secondary)]">
                {rerankAvailable ? (
                  <>
                    Applies{" "}
                    <span className="font-mono">
                      {backendSettings?.reranker.model_name ??
                        "cross-encoder/ms-marco-MiniLM-L-6-v2"}
                    </span>{" "}
                    rescoring after RRF fusion. Adds ~2.45s CPU latency per query.
                  </>
                ) : (
                  "Disabled in the slim cloud runtime (PyTorch/sentence-transformers omitted for 512 MB memory footprint); Hybrid RRF is used automatically."
                )}
              </p>
            </div>
            <Switch
              checked={rerankAvailable ? querySettings.enable_rerank : false}
              disabled={!rerankAvailable}
              onCheckedChange={(checked) =>
                onUpdateQuerySettings({ enable_rerank: Boolean(checked) })
              }
              aria-label="Toggle cross-encoder reranker"
            />
          </div>

          {/* Context Token Budget */}
          <div className="space-y-2 border-t border-[var(--border)]/60 pt-4">
            <div className="flex items-center justify-between">
              <div>
                <div className="text-sm font-medium text-[var(--text-primary)]">
                  Context token budget
                </div>
                <p className="text-xs text-[var(--text-secondary)]">
                  Maximum prompt evidence tokens allocated before truncating lower-ranked chunks
                  (1,200–4,800).
                </p>
              </div>
              <Badge variant="accent" className="font-mono text-xs">
                {querySettings.max_context_tokens.toLocaleString()} tok
              </Badge>
            </div>
            <Slider
              min={1200}
              max={4800}
              step={200}
              value={[querySettings.max_context_tokens]}
              onValueChange={([val]) => onUpdateQuerySettings({ max_context_tokens: val })}
              aria-label="Context token budget"
            />
          </div>
        </CardContent>
      </Card>

      {/* Read-only Model & Backend Information */}
      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[var(--accent)]" />
              Generation & Embedding Models
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-2 space-y-2 font-mono text-xs text-[var(--text-secondary)]">
            <InfoRow
              label="LLM Provider"
              value={backendSettings?.llm.provider ?? "ollama"}
            />
            <InfoRow
              label="Generator Model"
              value={backendSettings?.llm.model ?? "qwen2.5:3b"}
            />
            <InfoRow
              label={`${providerLabel} Status`}
              value={health?.ollama.message ?? "Checking..."}
            />
            <InfoRow
              label="Context Window"
              value={`${backendSettings?.llm.context_window ?? 4096} tokens`}
            />
            <InfoRow
              label="Temperature / Max Out"
              value={`${backendSettings?.llm.temperature ?? 0.1} / ${
                backendSettings?.llm.max_tokens ?? 1536
              } tok`}
            />
            <InfoRow
              label="Embedding Model"
              value={`${backendSettings?.embedding.model_name ?? "BAAI/bge-base-en-v1.5"} (${
                backendSettings?.embedding.dimension ?? 768
              }d)`}
            />
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2">
              <Database className="h-4 w-4 text-[var(--accent)]" />
              Vector Storage & Session Data
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-2 space-y-2 font-mono text-xs text-[var(--text-secondary)]">
            <InfoRow
              label="Qdrant Path"
              value={backendSettings?.storage.qdrant_path ?? "storage/qdrant"}
            />
            <InfoRow
              label="Collection"
              value={backendSettings?.storage.collection_name ?? "scholar_papers"}
            />
            <InfoRow
              label="Qdrant Status"
              value={health?.qdrant.message ?? "Checking..."}
            />
            <InfoRow
              label="Excluded Sections"
              value={(backendSettings?.storage.exclude_sections ?? ["References"]).join(", ")}
            />
            <div className="flex items-center justify-between border-t border-[var(--border)]/60 pt-3 font-sans">
              <span className="text-xs text-[var(--text-secondary)]">
                Recent queries stored locally ({recentQueriesCount})
              </span>
              <Button
                variant="outline"
                size="sm"
                disabled={recentQueriesCount === 0}
                onClick={onClearRecentQueries}
              >
                <Trash2 className="h-3.5 w-3.5" />
                Clear history
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>

      {/* About ScholarRAG */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-[var(--accent)]" />
            About ScholarRAG
          </CardTitle>
        </CardHeader>
        <CardContent className="pt-2 space-y-2 text-xs leading-relaxed text-[var(--text-secondary)]">
          <p>
            ScholarRAG is a Hybrid Retrieval-Augmented Generation research assistant over a curated
            30-paper arXiv ML corpus (1,924 persistent chunks in Qdrant). It combines BGE dense
            embeddings and in-memory BM25Okapi via Reciprocal Rank Fusion (k=60), generates
            grounded citations (via local Ollama Qwen 2.5 3B or configured cloud REST providers),
            and performs deterministic Level-1 / Level-2 citation verification plus display-layer
            index reconciliation.
          </p>
          <div className="flex items-start gap-2 rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 p-2.5">
            <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
            <span>
              Backend configuration defaults are read from{" "}
              <span className="font-mono text-[var(--text-primary)]">configs/settings.yaml</span>.
              Model weights and corpus ingestion remain strictly local.
            </span>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

function InfoRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-3 py-0.5">
      <span className="font-sans text-[var(--text-secondary)]">{label}</span>
      <span className="truncate text-right text-[var(--text-primary)]">{value}</span>
    </div>
  );
}
