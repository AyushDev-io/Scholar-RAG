import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

with open(PROJECT_ROOT / 'evaluation' / 'dataset' / 'scholarrag_eval_v1.json', 'r', encoding='utf-8') as f:
    bench = json.load(f)
questions = {q['question_id']: q for q in bench.get('questions', bench)}

results = {}
with open(PROJECT_ROOT / 'evaluation' / 'results' / 'phase_4d2_generation_results.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            r = json.loads(line)
            results[r['question_id']] = r

print("--- CANDIDATE M QUESTIONS ---")
for qid in ['M002', 'M004', 'M007', 'M008', 'M010']:
    q = questions[qid]
    r = results[qid]
    print(f"\n[{qid}] Diff: {q['difficulty']} | Topic: {q['topic']}")
    print(f"Question: {q['question']}")
    print(f"Abstained: {r['abstained']}")
    print(f"Citations: {r['citation_summary']['total_citations']} (invalid: {r['citation_summary']['invalid_citations_count']})")
    print(f"Gold chunks: {q['relevant_chunk_ids']}")
    ret_ids = r.get('retrieved_chunk_ids', [])
    ret_gold = [cid for cid in q['relevant_chunk_ids'] if cid in ret_ids]
    print(f"Retrieved gold: {len(ret_gold)}/{len(q['relevant_chunk_ids'])}")

print("\n--- CANDIDATE U QUESTIONS ---")
for qid in ['U001', 'U008', 'U016', 'U021', 'U024']:
    q = questions[qid]
    r = results[qid]
    print(f"\n[{qid}] Diff: {q['difficulty']} | Topic: {q['topic']}")
    print(f"Question: {q['question']}")
    print(f"Reasoning / Why unanswerable: {q['reasoning']}")
    print(f"Abstained: {r['abstained']}")
    print(f"Citations: {r['citation_summary']['total_citations']} (invalid: {r['citation_summary']['invalid_citations_count']})")

