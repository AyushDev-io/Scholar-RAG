import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

with open(PROJECT_ROOT / 'evaluation' / 'dataset' / 'scholarrag_eval_v1.json', 'r', encoding='utf-8') as f:
    bench = json.load(f)
questions = bench.get('questions', bench)

m_qs = [q for q in questions if q['question_id'].startswith('M')]
u_qs = [q for q in questions if q['question_id'].startswith('U')]

results = {}
with open(PROJECT_ROOT / 'evaluation' / 'results' / 'phase_4d2_generation_results.jsonl', 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            r = json.loads(line)
            results[r['question_id']] = r

print("=== M QUESTIONS ===")
for q in m_qs:
    qid = q['question_id']
    r = results.get(qid, {})
    abstained = r.get('abstained', False)
    cits = r.get('citation_summary', {})
    total_c = cits.get('total_citations', 0)
    inv_c = cits.get('invalid_citations_count', 0)
    diff = q.get('difficulty', '')
    g_count = len(q.get('relevant_chunk_ids', []))
    ans_len = len(r.get('generated_answer', ''))
    print(f"{qid} ({diff}): abstained={abstained}, cits={total_c}, invalid={inv_c}, gold_chunks={g_count}, ans_len={ans_len}")

print("\n=== U QUESTIONS ===")
for q in u_qs:
    qid = q['question_id']
    r = results.get(qid, {})
    abstained = r.get('abstained', False)
    cits = r.get('citation_summary', {})
    total_c = cits.get('total_citations', 0)
    inv_c = cits.get('invalid_citations_count', 0)
    diff = q.get('difficulty', '')
    ans_len = len(r.get('generated_answer', ''))
    print(f"{qid} ({diff}): abstained={abstained}, cits={total_c}, invalid={inv_c}, ans_len={ans_len}")

