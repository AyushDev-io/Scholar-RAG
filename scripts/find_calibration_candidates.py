import json
from pathlib import Path

# Load frozen benchmark questions and chunks
with open("evaluation/dataset/scholarrag_eval_v1.json", "r", encoding="utf-8") as f:
    bench = json.load(f)

frozen_questions = [q["question"] for q in bench["questions"]]
frozen_chunk_ids = set()
for q in bench["questions"]:
    for cid in q.get("relevant_chunk_ids", []):
        frozen_chunk_ids.add(cid)

print(f"Frozen benchmark questions: {len(frozen_questions)}")
print(f"Frozen gold chunk IDs: {len(frozen_chunk_ids)}")

# Look at available chunks across data/processed/*.jsonl
processed_dir = Path("data/processed")
papers = sorted(list(processed_dir.glob("*.jsonl")))
print(f"Found {len(papers)} paper jsonl files.")

candidate_chunks = []
for p in papers:
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            chunk = json.loads(line)
            cid = chunk["chunk_id"]
            sec = chunk.get("section", "")
            if sec == "References":
                continue
            if cid in frozen_chunk_ids:
                continue
            candidate_chunks.append(chunk)

print(f"Available candidate chunks (non-reference, not in frozen gold): {len(candidate_chunks)}")

# Sample a few papers to examine their contents
sample_papers = ["2611.14401", "2611.14415", "2611.14424", "2611.14467", "2611.14480", "2611.14491", "2611.14511"]
for sp in sample_papers:
    p_chunks = [c for c in candidate_chunks if c["arxiv_id"] == sp]
    print(f"\n--- Paper {sp} ({len(p_chunks)} non-gold chunks) ---")
    for c in p_chunks[:3]:
        print(f"  [{c['chunk_id']}] Section: {c.get('section')} | Text: {c.get('text', '')[:120]}...")

