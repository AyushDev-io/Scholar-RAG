"""Check exact values from retrieval, ablation, and reliability results."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_json(p):
    with open(PROJECT_ROOT / p, "r", encoding="utf-8") as f:
        return json.load(f)

# 1. Retrieval comparison
dense = load_json("evaluation/results/baseline_dense_retrieval_v1.json")
bm25 = load_json("evaluation/results/bm25_retrieval_v1.json")
hybrid = load_json("evaluation/results/hybrid_rrf_retrieval_v1.json")
rerank = load_json("evaluation/results/cross_encoder_reranking_v1.json")

print("=== RETRIEVAL COMPARISON (Answerable 50) ===")
for name, d in [("Dense (bge-base)", dense), ("BM25", bm25), ("Hybrid RRF", hybrid), ("Cross-Encoder", rerank)]:
    m = d["summary_metrics"]["answerable_overall"]
    lat = d["environment"].get("mean_warm_latency_s", d["environment"].get("p50_latency_s", 0))
    print(f"\n{name}:")
    print(f"  Recall@1:  {m.get('mean_recall@1', 0):.4f}")
    print(f"  Recall@3:  {m.get('mean_recall@3', 0):.4f}")
    print(f"  Recall@5:  {m.get('mean_recall@5', 0):.4f}")
    print(f"  Recall@10: {m.get('mean_recall@10', 0):.4f}")
    print(f"  MRR:       {m.get('mean_mrr', 0):.4f}")
    print(f"  nDCG@5:    {m.get('mean_ndcg@5', 0):.4f}")
    print(f"  nDCG@10:   {m.get('mean_ndcg@10', 0):.4f}")
    print(f"  Complete Evidence Set@10: {m.get('complete_evidence_set@10', 0):.4f}")
    print(f"  Warm Latency: {lat*1000:.1f} ms")

print("\n=== RETRIEVAL BREAKDOWN (Single-Hop 30 vs Multi-Chunk 20) ===")
for name, d in [("Dense (bge-base)", dense), ("BM25", bm25), ("Hybrid RRF", hybrid), ("Cross-Encoder", rerank)]:
    sh = d["summary_metrics"]["single_hop_factual"]
    mc = d["summary_metrics"]["multi_chunk_synthesis"]
    print(f"\n{name}:")
    print(f"  Single-Hop:   Recall@10={sh.get('mean_recall@10', 0):.4f}, MRR={sh.get('mean_mrr', 0):.4f}, CES@10={sh.get('complete_evidence_set@10', 0):.4f}")
    print(f"  Multi-Chunk:  Recall@10={mc.get('mean_recall@10', 0):.4f}, MRR={mc.get('mean_mrr', 0):.4f}, CES@10={mc.get('complete_evidence_set@10', 0):.4f}")

# 2. Phase 3D Ablation
print("\n=== PHASE 3D ABLATION ===")
p3d = load_json("evaluation/results/phase_3d_ablation_results.json")
if "configurations" in p3d:
    for c in p3d["configurations"]:
        print(c.get("name", c.get("config_id")), ":", c.get("metrics", {}))
elif "configs" in p3d:
    print(json.dumps(p3d["configs"], indent=2))
else:
    print("p3d keys:", list(p3d.keys()))
    # print summary or configs
    for k in p3d.keys():
        if k != "per_question":
            print(k, ":", type(p3d[k]))

# 3. Phase 3E Reliability
print("\n=== PHASE 3E RELIABILITY ===")
p3e = load_json("evaluation/results/phase_3e_reliability_results.json")
print("p3e keys:", list(p3e.keys()))
if "roc_auc" in p3e or "auc" in p3e:
    print(json.dumps({k: p3e[k] for k in p3e if "auc" in k.lower() or "score" in k.lower() or "summary" in k.lower()}, indent=2))
else:
    print(json.dumps(p3e, indent=2)[:1500])

