import { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Database,
  Info,
  RefreshCw,
  ShieldCheck,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";
import type { OverviewResponse } from "@/types/api";

interface SystemOverviewProps {
  overview: OverviewResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
}

type StrategyFilter = "all" | "dense" | "bm25" | "hybrid" | "hybrid_ce";

export function SystemOverview({
  overview,
  loading,
  error,
  onRetry,
}: SystemOverviewProps) {
  const [strategyFilter, setStrategyFilter] = useState<StrategyFilter>("all");

  const filteredConfigs = useMemo(() => {
    if (!overview) return [];
    if (strategyFilter === "all") return overview.retrieval_configs;
    return overview.retrieval_configs.filter((cfg) => cfg.strategy === strategyFilter);
  }, [overview, strategyFilter]);

  if (loading && !overview) {
    return (
      <Card>
        <CardContent className="p-8 text-center text-sm text-[var(--text-secondary)]">
          Loading offline evaluation results...
        </CardContent>
      </Card>
    );
  }

  if (error && !overview) {
    return (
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
    );
  }

  if (!overview) return null;

  const { composition, retrieval_highlight, generation_highlight } = overview;

  return (
    <div className="space-y-6 pb-6">
      {/* Page Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <h1 className="text-xl font-semibold tracking-tight text-[var(--text-primary)]">
            System Overview & Benchmark Evaluation
          </h1>
          <p className="text-xs text-[var(--text-secondary)]">
            Verified quantitative metrics from the frozen ScholarRAG evaluation suite.
          </p>
        </div>
        <Badge variant="neutral" className="font-mono text-[11px]">
          {overview.benchmark_name}
        </Badge>
      </div>

      {/* Explicit Offline vs Live Disclosure */}
      <div className="flex items-start gap-2.5 rounded-xl border border-[var(--accent)]/30 bg-[var(--accent-soft)]/50 px-4 py-3 text-xs text-[var(--text-primary)]">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />
        <p className="leading-relaxed">
          <strong>Offline Benchmark Disclosure:</strong> All metrics on this page are static
          results from the frozen evaluation artifacts (<span className="font-mono">evaluation/results/</span>
          ) across <strong>{overview.total_questions} questions</strong> and{" "}
          <strong>{overview.corpus_papers} papers</strong>. They do not represent live session
          telemetry.
        </p>
      </div>

      {/* Benchmark & Corpus Composition */}
      <Card>
        <CardHeader className="pb-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Database className="h-4 w-4 text-[var(--accent)]" />
              <CardTitle>Corpus & Frozen Benchmark Composition</CardTitle>
            </div>
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px]">
              <Badge variant="neutral">{overview.corpus_papers} Papers</Badge>
              <Badge variant="neutral">{overview.corpus_chunks.toLocaleString()} Chunks</Badge>
              <Badge variant="neutral">{overview.total_questions} Questions</Badge>
              <Badge variant="neutral">{overview.retrieval_configs_count} Configs</Badge>
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-3 pt-2">
          {/* Segmented Composition Bar */}
          <div className="flex h-2.5 w-full overflow-hidden rounded-full bg-[var(--surface-elevated)]">
            <div
              className="bg-[var(--accent)]"
              style={{ width: `${(composition.single_hop / overview.total_questions) * 100}%` }}
              title={`Single-Hop: ${composition.single_hop}`}
            />
            <div
              className="bg-[var(--status-success)]"
              style={{ width: `${(composition.multi_chunk / overview.total_questions) * 100}%` }}
              title={`Multi-Chunk: ${composition.multi_chunk}`}
            />
            <div
              className="bg-[var(--status-warning)]"
              style={{ width: `${(composition.unanswerable / overview.total_questions) * 100}%` }}
              title={`Unanswerable: ${composition.unanswerable}`}
            />
          </div>

          <div className="grid gap-3 sm:grid-cols-3 text-xs">
            <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 p-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-[var(--accent)]" />
                <span className="font-medium text-[var(--text-primary)]">Single-Hop Factual</span>
              </div>
              <span className="font-mono font-semibold text-[var(--text-primary)]">
                {composition.single_hop}
              </span>
            </div>
            <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 p-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-[var(--status-success)]" />
                <span className="font-medium text-[var(--text-primary)]">Multi-Chunk Synthesis</span>
              </div>
              <span className="font-mono font-semibold text-[var(--text-primary)]">
                {composition.multi_chunk}
              </span>
            </div>
            <div className="rounded-lg border border-[var(--border)] bg-[var(--bg)]/50 p-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full bg-[var(--status-warning)]" />
                <span className="font-medium text-[var(--text-primary)]">Unanswerable Control</span>
              </div>
              <span className="font-mono font-semibold text-[var(--text-primary)]">
                {composition.unanswerable}
              </span>
            </div>
          </div>
        </CardContent>
      </Card>

      {/* Section 1: Retrieval Evaluation (Distinct from Generation) */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-[var(--accent)]" />
            <h2 className="text-base font-semibold text-[var(--text-primary)]">
              1. Retrieval Evaluation (50 Answerable Questions)
            </h2>
          </div>
          <Badge variant="accent" className="font-mono text-[10px]">
            Default: {retrieval_highlight.config_name}
          </Badge>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Recall@10"
            value={`${(retrieval_highlight.recall_at_10 * 100).toFixed(0)}%`}
            sub={`Hybrid RRF (k=60) · ${retrieval_highlight.evaluated_questions} queries`}
          />
          <MetricCard
            label="MRR"
            value={retrieval_highlight.mrr.toFixed(4)}
            sub={`nDCG@10: ${retrieval_highlight.ndcg_at_10.toFixed(4)}`}
          />
          <MetricCard
            label="Complete Evidence Set@10"
            value={`${(retrieval_highlight.complete_evidence_set_at_10 * 100).toFixed(0)}%`}
            sub="All gold chunks retrieved (42/50)"
          />
          <MetricCard
            label="Retrieval Configs Evaluated"
            value={String(overview.retrieval_configs_count)}
            sub={`Default P50: ${retrieval_highlight.p50_latency_ms.toFixed(2)} ms (CPU)`}
          />
        </div>

        {/* 16-Configuration Ablation Matrix */}
        <Card>
          <CardHeader className="pb-3 border-b border-[var(--border)]/70">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle>
                Retrieval Ablation Study ({overview.retrieval_configs_count} Configurations)
              </CardTitle>
              <div className="flex flex-wrap items-center gap-1.5">
                {(["all", "dense", "bm25", "hybrid", "hybrid_ce"] as StrategyFilter[]).map(
                  (strat) => (
                    <button
                      key={strat}
                      type="button"
                      onClick={() => setStrategyFilter(strat)}
                      className={cn(
                        "rounded-full border px-2.5 py-0.5 font-mono text-[11px] transition-colors cursor-pointer",
                        strategyFilter === strat
                          ? "border-[var(--accent)] bg-[var(--accent-soft)] text-[var(--accent)]"
                          : "border-[var(--border)] bg-[var(--bg)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                      )}
                    >
                      {strat}
                    </button>
                  )
                )}
              </div>
            </div>
          </CardHeader>
          <CardContent className="p-0 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-[var(--border)] bg-[var(--bg)]/60 font-mono text-[11px] text-[var(--text-secondary)]">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Configuration</th>
                  <th className="px-3 py-2.5 font-medium">Strategy</th>
                  <th className="px-3 py-2.5 font-medium text-right">Top-K</th>
                  <th className="px-3 py-2.5 font-medium text-right">Recall@10</th>
                  <th className="px-3 py-2.5 font-medium text-right">Complete@10</th>
                  <th className="px-3 py-2.5 font-medium text-right">MRR</th>
                  <th className="px-3 py-2.5 font-medium text-right">P50 (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)]/60 font-mono text-[11px]">
                {filteredConfigs.map((cfg) => {
                  const isDefault = cfg.config_name === "hybrid_no_instr_k10";
                  return (
                    <tr
                      key={cfg.config_name}
                      className={cn(
                        "transition-colors hover:bg-[var(--surface-elevated)]/40",
                        isDefault && "bg-[var(--accent-soft)]/40"
                      )}
                    >
                      <td className="px-4 py-2 text-[var(--text-primary)]">
                        <div className="flex items-center gap-2">
                          <span>{cfg.config_name}</span>
                          {isDefault && (
                            <Badge variant="accent" className="font-sans text-[9px]">
                              Default
                            </Badge>
                          )}
                        </div>
                      </td>
                      <td className="px-3 py-2 text-[var(--text-secondary)]">{cfg.strategy}</td>
                      <td className="px-3 py-2 text-right text-[var(--text-secondary)]">
                        {cfg.output_top_k}
                      </td>
                      <td className="px-3 py-2 text-right font-medium text-[var(--text-primary)]">
                        {(cfg.recall_at_10 * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2 text-right text-[var(--text-primary)]">
                        {(cfg.complete_at_10 * 100).toFixed(1)}%
                      </td>
                      <td className="px-3 py-2 text-right text-[var(--text-primary)]">
                        {cfg.mrr.toFixed(4)}
                      </td>
                      <td className="px-3 py-2 text-right text-[var(--text-secondary)]">
                        {cfg.latency_p50_ms.toFixed(2)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </CardContent>
        </Card>
      </div>

      {/* Section 2: Generation & Citation Evaluation (Distinct from Retrieval) */}
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[var(--status-success)]" />
            <h2 className="text-base font-semibold text-[var(--text-primary)]">
              2. Generation & Citation Evaluation (All {generation_highlight.evaluated_questions}{" "}
              Questions)
            </h2>
          </div>
          <Badge variant="neutral" className="font-mono text-[10px]">
            Model: {generation_highlight.model} (CPU)
          </Badge>
        </div>

        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Level-1 Citation Validity"
            value={`${(generation_highlight.level1_citation_validity_rate * 100).toFixed(2)}%`}
            sub={`${generation_highlight.valid_citations_count} / ${generation_highlight.total_citations_emitted} emitted citations`}
          />
          <MetricCard
            label="Unanswerable Abstention"
            value={`${(generation_highlight.unanswerable_abstention_rate * 100).toFixed(0)}%`}
            sub="24 / 25 unanswerable abstained"
          />
          <MetricCard
            label="Answered vs Abstained"
            value={`${generation_highlight.substantive_answers} / ${generation_highlight.abstentions}`}
            sub={`Across ${generation_highlight.evaluated_questions} frozen questions`}
          />
          <MetricCard
            label="Offline CPU Latency"
            value={`${generation_highlight.p50_generation_s.toFixed(1)}s`}
            sub={`Mean ${generation_highlight.mean_generation_s.toFixed(2)}s · L3: ${generation_highlight.level3_status}`}
          />
        </div>

        <Card>
          <CardContent className="p-4 flex items-start gap-2.5 text-xs text-[var(--text-secondary)]">
            <Activity className="mt-0.5 h-4 w-4 shrink-0 text-[var(--accent)]" />
            <div className="space-y-1 leading-relaxed">
              <div>
                <strong className="text-[var(--text-primary)]">
                  Syntactic Existence vs. Semantic Entailment:
                </strong>{" "}
                Level-1 validation verifies regex format, context document bounds, and canonical
                chunk ID alignment. Level-3 semantic entailment remains explicitly{" "}
                <span className="font-mono text-[var(--text-primary)]">
                  {generation_highlight.level3_status}
                </span>
                .
              </div>
              <div className="flex items-center gap-1.5 text-[11px]">
                <CheckCircle2 className="h-3.5 w-3.5 text-[var(--status-success)]" />
                <span>
                  100% of substantive answers (39/39) emitted inline citations in the offline run.
                </span>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

function MetricCard({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub: string;
}) {
  return (
    <Card>
      <CardContent className="p-4 space-y-1">
        <div className="text-xs font-medium text-[var(--text-secondary)]">{label}</div>
        <div className="font-mono text-2xl font-semibold tracking-tight text-[var(--text-primary)]">
          {value}
        </div>
        <div className="text-[11px] text-[var(--text-secondary)]">{sub}</div>
      </CardContent>
    </Card>
  );
}
