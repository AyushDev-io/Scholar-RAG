import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

p3d = json.load(open(PROJECT_ROOT / "evaluation/results/phase_3d_ablation_results.json", "r", encoding="utf-8"))
print("=== P3D KEYS ===")
print(list(p3d.keys()))
for k in p3d:
    if k != "per_question_results":
        print(f"\n[{k}]:")
        print(json.dumps(p3d[k], indent=2)[:1000])

p3e = json.load(open(PROJECT_ROOT / "evaluation/results/phase_3e_reliability_results.json", "r", encoding="utf-8"))
print("\n=== P3E KEYS ===")
print(list(p3e.keys()))
for k in p3e:
    if k != "per_question_results":
        print(f"\n[{k}]:")
        print(json.dumps(p3e[k], indent=2)[:1000])

