"""Build Consolidated Human Review Tracker for 20 Representative Questions."""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

with open(PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json", "r", encoding="utf-8") as f:
    bench = json.load(f)
bench_qs = {q["question_id"]: q for q in bench.get("questions", bench)}

results_path = PROJECT_ROOT / "evaluation" / "results" / "phase_4d2_generation_results.jsonl"
results = {}
with open(results_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            r = json.loads(line)
            results[r["question_id"]] = r

f_keys = [f"F{i:03d}" for i in range(1, 11)]
m_keys = ["M002", "M004", "M007", "M008", "M010"]
u_keys = ["U001", "U008", "U016", "U021", "U024"]
all_20 = f_keys + m_keys + u_keys

md = []
md.append("# ScholarRAG — Phase 5B: Consolidated Human Review Tracker (20 Representative Questions)")
md.append("\n**Evaluation Protocol:** Controlled 20-Question Representative Sample Audit  ")
md.append("**Review Status:** ALL JUDGMENTS PENDING (Manual Human Review Required)  ")
md.append("**Audit Scope:** This tracker monitors exactly 20 representative questions drawn from the 75-question frozen benchmark across all three primary evaluation strata: 10 Factual Single-Hop (`F001`–`F010`), 5 Multi-Chunk Synthesis (`M002`, `M004`, `M007`, `M008`, `M010`), and 5 Unanswerable / Distractor questions (`U001`, `U008`, `U016`, `U021`, `U024`).  ")
md.append("> [!IMPORTANT]\n> This represents a structured **20-question representative human audit**, not a complete manual review of all 75 benchmark questions. The sample is purposefully stratified to cover canonical successes, multi-chunk synthesis limits, citation index swaps, and abstention edge cases without modifying or overfitting the frozen test set.\n")
md.append("---\n")

md.append("## 1. Master Review Ledger (20 Representative Questions)\n")
md.append("| Question ID | Category | Topic Summary | Correctness | Completeness | Evidence Support | Citation Quality | Abstention Approp. | Final Judgment | Review Status |")
md.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

for qid in all_20:
    q = bench_qs[qid]
    r = results[qid]
    cat = q.get("question_type", "single_hop")
    topic = q.get("topic", "N/A")
    if len(topic) > 30:
        topic = topic[:28] + ".."
    md.append(f"| **`{qid}`** | `{cat}` | {topic} | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` | `pending` |")

md.append("\n---\n")

md.append("## 2. Review Packet Breakdown by Stratum\n")

md.append("### Stratum 1: Factual Single-Hop Questions (`F001`–`F010`)")
md.append("- **Review Packet File:** [phase_5a_batch_01_F001_F010.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5a_batch_01_F001_F010.md)")
md.append("- **Core Questions:** `F001`, `F002`, `F003`, `F004`, `F005`, `F006`, `F007`, `F008`, `F009`, `F010`")
md.append("- **Evaluation Focus:** Factual extraction fidelity, exact numerical / hyperparameter accuracy, handling of citation doc indices (e.g. `F002` index swap), and detection of unwarranted abstention on answerable single-hop questions (`F006`, `F008`).\n")

md.append("### Stratum 2: Multi-Chunk Synthesis Questions (`M002`, `M004`, `M007`, `M008`, `M010`)")
md.append("- **Review Packet File:** [phase_5b_batch_02_M001_M020.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5b_batch_02_M001_M020.md)")
md.append("- **Core Questions:**")
md.append("  - `M002` (hard): Incomplete multi-chunk synthesis (only 1 of 2 gold chunks cited).")
md.append("  - `M004` (medium): Successful multi-chunk synthesis with 3 valid citations across both required chunks.")
md.append("  - `M007` (hard): Cross-paper multi-chunk question that abstained (`INSUFFICIENT_EVIDENCE`) when 1 of 2 gold chunks was retrieved.")
md.append("  - `M008` (medium): Synthesis across thermodynamic equations containing an arXiv ID typo in citation.")
md.append("  - `M010` (medium): Cross-paper synthesis containing two internal document index swaps.")
md.append("- **Evaluation Focus:** Synthesis completeness, whether both facets of the prompt are answered, and whether cross-chunk reasoning is grounded or confabulated.\n")

md.append("### Stratum 3: Unanswerable & Distractor Questions (`U001`, `U008`, `U016`, `U021`, `U024`)")
md.append("- **Review Packet File:** [phase_5b_batch_03_U001_U025.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/review_batches/phase_5b_batch_03_U001_U025.md)")
md.append("- **Core Questions:**")
md.append("  - `U001` (hard): Out-of-corpus hardware topic (FlashAttention-3 Hopper SRAM). Correctly abstained.")
md.append("  - `U008` (hard): Out-of-corpus GNN over-smoothing topic. Correctly abstained.")
md.append("  - `U016` (hard): **Benchmark failure case:** The only unanswerable question where the generator failed to abstain and attempted a hallucinated answer.")
md.append("  - `U021` (medium): Cross-domain distractor question conflating MaLoRA and REAL loss. Correctly abstained.")
md.append("  - `U024` (medium): False-premise visual routing question. Correctly abstained.")
md.append("- **Evaluation Focus:** Precision of abstention, resilience against seductive distractors, and verification that model does not invent facts when evidence is absent.\n")

md.append("## 3. Human Evaluation Instructions & Rubric Summary")
md.append("Reviewers must score each question according to the [evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md):")
md.append("1. **Correctness:** `correct` | `partially_correct` | `incorrect` | `unanswerable_handled_correctly`")
md.append("2. **Completeness:** `complete` | `partial` | `missing_aspect` | `not_applicable`")
md.append("3. **Evidence Support:** `fully_supported` | `partially_supported` | `unsupported_claim` | `not_applicable`")
md.append("4. **Citation Quality:** `accurate` | `inaccurate_offset` | `missing_citation` | `not_applicable`")
md.append("5. **Abstention Appropriateness:** `appropriate_abstention` | `unwarranted_abstention` | `failure_to_abstain` | `not_applicable`")
md.append("6. **Final Human Judgment:** `ACCEPT` (Satisfies research/portfolio standards) | `FLAG` (Defect identified, see notes) | `REJECT` (Fatal hallucination or non-grounded claim)")

with open(PROJECT_ROOT / "evaluation" / "PHASE_5B_HUMAN_REVIEW_TRACKER.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md))

print("Saved PHASE_5B_HUMAN_REVIEW_TRACKER.md successfully.")

