import json

with open("evaluation/results/phase_3d_ablation_results.json", "r", encoding="utf-8") as f:
    data = json.load(f)

cfgs = data["configurations"]
header = f"{'Config':<32} | {'Rec@5':<6} | {'Rec@10':<6} | {'Comp@5':<6} | {'Comp@10':<7} | {'MRR':<6} | {'nDCG@10':<7} | {'P50_ms':<9} | {'Mean_ms':<9}"
print(header)
print("-" * len(header))

for k, v in cfgs.items():
    ans = v["answerable_overall"]
    lat = v["latencies"]["total_pipeline"]
    r5 = ans.get("mean_recall@5", 0.0)
    r10 = ans.get("mean_recall@10", 0.0)
    c5 = ans.get("complete_evidence_set@5", 0.0)
    c10 = ans.get("complete_evidence_set@10", 0.0)
    mrr = ans.get("mean_mrr", 0.0)
    ndcg10 = ans.get("mean_ndcg@10", 0.0)
    p50 = lat.get("p50_ms", 0.0)
    mean_lat = lat.get("mean_ms", 0.0)
    print(f"{k:<32} | {r5:<6.4f} | {r10:<6.4f} | {c5:<6.4f} | {c10:<7.4f} | {mrr:<6.4f} | {ndcg10:<7.4f} | {p50:<9.2f} | {mean_lat:<9.2f}")

print("\n" + "=" * 80)
print("CATEGORY BREAKDOWN:")
print("=" * 80)
for k, v in cfgs.items():
    single = v["single_hop_factual"]
    multi = v["multi_chunk_synthesis"]
    unans = v["unanswerable_analysis"]
    print(f"[{k}]")
    print(f"  Single-Hop Factual:  Rec@5={single.get('mean_recall@5')}, Comp@5={single.get('complete_evidence_set@5')}, Comp@10={single.get('complete_evidence_set@10')}, MRR={single.get('mean_mrr')}")
    print(f"  Multi-Chunk:         Rec@5={multi.get('mean_recall@5')}, Rec@10={multi.get('mean_recall@10')}, Comp@5={multi.get('complete_evidence_set@5')}, Comp@10={multi.get('complete_evidence_set@10')}, MRR={multi.get('mean_mrr')}")
    print(f"  Unanswerable Top-1:  Mean={unans.get('mean_top1_score')}, Min={unans.get('min_top1_score')}, Max={unans.get('max_top1_score')} vs Answerable Mean={unans.get('answerable_mean_top1_score')}")
    print()

