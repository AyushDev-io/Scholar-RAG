"""Inspect candidate pilot questions from frozen benchmark."""
import json

with open("evaluation/dataset/scholarrag_eval_v1.json", "r", encoding="utf-8") as f:
    questions = json.load(f)["questions"]

qmap = {q["question_id"]: q for q in questions}
selected_ids = ["F001", "F002", "F011", "M001", "M002", "M006", "U001", "U005", "U021"]

for qid in selected_ids:
    q = qmap[qid]
    print("=" * 70)
    print(f"ID: {q['question_id']} | Type: {q['question_type']} | Topic: {q.get('topic')}")
    print(f"Question: {q['question']}")
    print(f"Gold Chunks ({len(q.get('relevant_chunk_ids', []))}): {q.get('relevant_chunk_ids')}")
    ans = q.get("expected_answer", "")
    print(f"Expected Answer: {ans[:120]}...")
