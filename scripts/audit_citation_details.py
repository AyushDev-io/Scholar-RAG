"""Audit citation failures and extract full context data for F001-F010."""
import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.vector_store import QdrantVectorStore

# 1. Load paper metadata
papers_meta_path = PROJECT_ROOT / "data" / "metadata" / "papers_metadata.jsonl"
papers_meta = {}
with open(papers_meta_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            p = json.loads(line)
            papers_meta[p["arxiv_id"]] = p

# 2. Scroll all chunks from Qdrant
print("Loading all chunks from Qdrant...")
vs = QdrantVectorStore()
client = vs.client
col = vs.collection_name

all_points = []
offset = None
while True:
    res, offset = client.scroll(collection_name=col, limit=500, offset=offset, with_payload=True, with_vectors=False)
    all_points.extend(res)
    if offset is None or not res:
        break

chunks_map = {p.payload["chunk_id"]: p.payload for p in all_points if p.payload and "chunk_id" in p.payload}
print(f"Loaded {len(chunks_map)} chunks from Qdrant.")

# 3. Load benchmark and results
bench_path = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
with open(bench_path, "r", encoding="utf-8") as f:
    bench_data = json.load(f)
bench_qs = {q["question_id"]: q for q in bench_data.get("questions", bench_data)}

results_path = PROJECT_ROOT / "evaluation" / "results" / "phase_4d2_generation_results.jsonl"
results = {}
with open(results_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if line:
            r = json.loads(line)
            results[r["question_id"]] = r

# 4. Audit the 6 citation failures across the whole benchmark
print("\n================ AUDIT OF 6 CITATION FAILURES ================")
invalid_recs = [r for r in results.values() if r["citation_summary"]["invalid_citations_count"] > 0]
failure_count = 0
audit_records = []

for r in invalid_recs:
    qid = r["question_id"]
    qtype = r["question_type"]
    budget = r["context_budget"]
    incl_ids = budget.get("included_chunk_ids", [])
    ret_ids = r.get("retrieved_chunk_ids", [])
    cits = r["citation_summary"]["citations"]
    
    for c in cits:
        if not c["level1_valid"]:
            failure_count += 1
            raw = c["raw_citation"]
            doc_idx = c["doc_index"]
            cid = c["chunk_id"]
            reason = c["level1_failure_reason"]
            
            exists_in_corpus = cid in chunks_map
            
            if doc_idx and 1 <= doc_idx <= len(incl_ids):
                actual_at_doc = incl_ids[doc_idx - 1]
                correct_doc_idx = (actual_at_doc == cid)
            else:
                actual_at_doc = None
                correct_doc_idx = False
                
            is_canonical = bool(re.match(r"^\d{4}\.\d{4,5}(?:v\d+)?#c\d+_[a-f0-9]+$", cid)) if cid else False
            in_context = cid in incl_ids
            in_retrieved = cid in ret_ids
            
            audit_item = {
                "failure_index": failure_count,
                "question_id": qid,
                "question_type": qtype,
                "raw_citation": raw,
                "parsed_doc_index": doc_idx,
                "parsed_chunk_id": cid,
                "validator_reason": reason,
                "exists_in_corpus": exists_in_corpus,
                "correct_doc_index": correct_doc_idx,
                "actual_chunk_at_doc_index": actual_at_doc,
                "matches_canonical_format": is_canonical,
                "included_in_context": in_context,
                "retrieved_in_pool": in_retrieved,
                "level1_valid": c["level1_valid"],
                "level2_valid": c.get("level2_lexically_relevant", False)
            }
            audit_records.append(audit_item)
            
            print(f"Failure #{failure_count}: [{qid}] {raw}")
            print(f"  Reason: {reason}")
            print(f"  Exists in corpus: {exists_in_corpus}")
            print(f"  Doc index correct: {correct_doc_idx} (Doc {doc_idx} is actually {actual_at_doc})")
            print(f"  Canonical format: {is_canonical}")
            print(f"  Included in context: {in_context} | Retrieved: {in_retrieved}")
            print(f"  L1 Valid: {c['level1_valid']} | L2 Valid: {c.get('level2_lexically_relevant', False)}")

# Save audit to json
with open(PROJECT_ROOT / "evaluation" / "results" / "phase_5a_citation_failure_audit.json", "w", encoding="utf-8") as f:
    json.dump(audit_records, f, indent=2)

# 5. Extract Batch 1 (F001 - F010) comprehensive packet
batch_1_data = []
for i in range(1, 11):
    qid = f"F{i:03d}"
    bq = bench_qs[qid]
    res = results[qid]
    
    gold_chunk_ids = bq.get("relevant_chunk_ids", [])
    gold_chunks = [chunks_map.get(cid) for cid in gold_chunk_ids if cid in chunks_map]
    
    ret_chunk_ids = res.get("retrieved_chunk_ids", [])
    ret_chunks = []
    for rank, cid in enumerate(ret_chunk_ids, 1):
        chk = chunks_map.get(cid, {})
        ret_chunks.append({
            "rank": rank,
            "chunk_id": cid,
            "title": chk.get("title", ""),
            "arxiv_id": chk.get("arxiv_id", ""),
            "section": chk.get("section", ""),
            "text": chk.get("text", "")
        })
        
    incl_chunk_ids = res["context_budget"].get("included_chunk_ids", [])
    incl_chunks = []
    for doc_idx, cid in enumerate(incl_chunk_ids, 1):
        chk = chunks_map.get(cid, {})
        incl_chunks.append({
            "doc_index": doc_idx,
            "chunk_id": cid,
            "title": chk.get("title", ""),
            "arxiv_id": chk.get("arxiv_id", ""),
            "section": chk.get("section", ""),
            "text": chk.get("text", "")
        })
        
    # Gather source paper metadata
    primary_arxiv_id = gold_chunks[0]["arxiv_id"] if gold_chunks else (ret_chunks[0]["arxiv_id"] if ret_chunks else "")
    primary_paper = papers_meta.get(primary_arxiv_id, {})
    
    item = {
        "question_id": qid,
        "question_type": bq.get("question_type", "single_hop"),
        "topic": bq.get("topic", ""),
        "question": bq["question"],
        "expected_answer": bq.get("expected_answer", ""),
        "gold_chunk_ids": gold_chunk_ids,
        "gold_chunks": [{
            "chunk_id": c["chunk_id"],
            "arxiv_id": c.get("arxiv_id", ""),
            "title": c.get("title", ""),
            "section": c.get("section", ""),
            "text": c.get("text", "")
        } for c in gold_chunks],
        "generated_answer": res["generated_answer"],
        "raw_response": res.get("raw_response", ""),
        "abstained": res["abstained"],
        "refusal_reason": res.get("refusal_reason"),
        "citation_summary": res["citation_summary"],
        "retrieved_chunks": ret_chunks,
        "included_chunks": incl_chunks,
        "primary_paper": {
            "arxiv_id": primary_arxiv_id,
            "title": primary_paper.get("title", ""),
            "authors": primary_paper.get("authors", []),
            "published": primary_paper.get("published", "")
        }
    }
    batch_1_data.append(item)

with open(PROJECT_ROOT / "evaluation" / "results" / "phase_5a_batch_01_extracted.json", "w", encoding="utf-8") as f:
    json.dump(batch_1_data, f, indent=2)

print("\nSuccessfully extracted Batch 1 data for F001 - F010.")
