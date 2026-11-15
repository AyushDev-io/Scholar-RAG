import json

with open("evaluation/results/phase_3d_per_question_results.json", "r", encoding="utf-8") as f:
    per_q = json.load(f)

print("--- Top Unanswerable questions by Cross-Encoder Top-1 logits ---")
unans = [q for q in per_q["hybrid_ce_pool20_k10"] if q["question_type"] == "unanswerable"]
unans_sorted = sorted(unans, key=lambda q: q["top_scores"][0] if q["top_scores"] else -99, reverse=True)
for q in unans_sorted[:10]:
    s = q["top_scores"][0] if q["top_scores"] else None
    print(f"{q['question_id']}: CE_top1={s:.4f} | Q: {q['question'][:80]}...")

print("\n--- Bottom Answerable questions by Cross-Encoder Top-1 logits ---")
ans = [q for q in per_q["hybrid_ce_pool20_k10"] if q["question_type"] in ["single_hop", "multi_chunk"]]
ans_sorted = sorted(ans, key=lambda q: q["top_scores"][0] if q["top_scores"] else 99)
for q in ans_sorted[:10]:
    s = q["top_scores"][0] if q["top_scores"] else None
    print(f"{q['question_id']} ({q['question_type']}): CE_top1={s:.4f} | Q: {q['question'][:80]}...")

print("\n--- Detailed breakdown for key failure / edge cases ---")
target_ids = ["M010", "M001", "U016", "U019", "U021", "U025"]
for qid in target_ids:
    q_data = next((q for q in per_q["hybrid_ce_pool20_k10"] if q["question_id"] == qid), None)
    if q_data:
        print(f"\nID: {qid} | Type: {q_data['question_type']}")
        print(f"Question: {q_data['question']}")
        print(f"Gold Chunks: {q_data['gold_chunk_ids']}")
        print(f"Top 3 Retrieved: {q_data['retrieved_chunk_ids'][:3]}")
        print(f"Top 3 CE Scores: {q_data['top_scores'][:3]}")
        print(f"Relevance Ranks: {q_data['relevance_ranks']}")
        print(f"Metrics: {q_data['metrics']}")
