"""Extract all exact recorded metrics from result JSON files."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_json(rel_path):
    p = PROJECT_ROOT / rel_path
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

print("=== RETRIEVAL RESULTS ===")
for name in ["baseline_dense_retrieval_v1.json", "bm25_retrieval_v1.json", "hybrid_rrf_retrieval_v1.json", "cross_encoder_reranking_v1.json"]:
    data = load_json(f"evaluation/results/{name}")
    print(f"\n--- {name} ---")
    if data:
        # Check keys
        summary = data.get("summary", data.get("metrics", data))
        print("Keys:", list(data.keys())[:10])
        if "metrics" in data:
            print("metrics:", json.dumps(data["metrics"], indent=2))
        elif "summary" in data:
            print("summary:", json.dumps(data["summary"], indent=2))
        else:
            print(json.dumps({k: v for k, v in data.items() if not isinstance(v, list)}, indent=2))

print("\n=== PHASE 3D ABLATION RESULTS ===")
p3d = load_json("evaluation/results/phase_3d_ablation_results.json")
if p3d:
    print("Keys:", list(p3d.keys()))
    if "configs" in p3d:
        for c, m in p3d["configs"].items():
            print(f"Config {c}:", m)
    elif "summary" in p3d:
        print(json.dumps(p3d["summary"], indent=2))
    else:
        print(json.dumps({k: v for k, v in p3d.items() if not isinstance(v, list)}, indent=2))

print("\n=== PHASE 3E RELIABILITY RESULTS ===")
p3e = load_json("evaluation/results/phase_3e_reliability_results.json")
if p3e:
    print(json.dumps(p3e, indent=2))

print("\n=== PHASE 4D.2 GENERATION SUMMARY ===")
p4d2 = load_json("evaluation/results/phase_4d2_generation_summary.json")
if p4d2:
    print(json.dumps(p4d2, indent=2))

