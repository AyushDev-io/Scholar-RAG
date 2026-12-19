import { ShieldAlert } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Card, CardContent } from "@/components/ui/card";

interface AbstentionBannerProps {
  refusalReason: string | null;
  candidateCount: number;
  retrievalLatencyS: number;
  totalLatencyS: number;
}

export function AbstentionBanner({
  refusalReason,
  candidateCount,
  retrievalLatencyS,
  totalLatencyS,
}: AbstentionBannerProps) {
  return (
    <Card className="border-[var(--status-warning-border)] bg-[var(--status-warning-bg)]">
      <CardContent className="p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2.5">
            <ShieldAlert className="h-5 w-5 text-[var(--status-warning)]" />
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Insufficient evidence in corpus
            </h3>
          </div>
          <Badge variant="warning" className="font-mono text-[11px]">
            {refusalReason || "INSUFFICIENT_EVIDENCE"}
          </Badge>
        </div>

        <p className="text-sm leading-relaxed text-[var(--text-primary)]">
          The generator determined that the {candidateCount} retrieved passages do not contain
          sufficient grounded evidence to answer this question without fabricating claims.
        </p>

        <div className="flex flex-wrap items-center gap-3 pt-1 font-mono text-[11px] text-[var(--text-secondary)]">
          <span>Retrieved: {candidateCount} chunks</span>
          <span>·</span>
          <span>Retrieval: {(retrievalLatencyS * 1000).toFixed(1)} ms</span>
          <span>·</span>
          <span>Total: {totalLatencyS.toFixed(2)} s</span>
          <span>·</span>
          <span>You can inspect the closest retrieved passages in the Evidence panel.</span>
        </div>
      </CardContent>
    </Card>
  );
}
