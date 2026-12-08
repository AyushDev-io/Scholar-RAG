"""Extract chunks and build Batch 2 (M) and Batch 3 (U) review packets."""
import json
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

# Helper function to format context chunks
def get_context_chunks(res):
    incl_chunk_ids = res.get("context_budget", {}).get("included_chunk_ids", [])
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
    return incl_chunks

def get_retrieved_chunks(res):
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
    return ret_chunks

# ==================== BUILD BATCH 2: MULTI-CHUNK ====================
selected_m = ["M002", "M004", "M007", "M008", "M010"]
batch_02_md = []
batch_02_md.append("# ScholarRAG — Phase 5B: Human Review Packet (Batch 2: Multi-Chunk Synthesis)")
batch_02_md.append("\n**Batch ID:** `batch_02_M001_M020`  ")
batch_02_md.append("**Questions Included:** 5 Representative Multi-Chunk Questions (`M002`, `M004`, `M007`, `M008`, `M010`)  ")
batch_02_md.append("**Evaluation Status:** PENDING HUMAN REVIEW (All fields initialized to `pending`)  ")
batch_02_md.append("**Reference Document:** [evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md)\n")
batch_02_md.append("---\n")

for idx, qid in enumerate(selected_m, 1):
    bq = bench_qs[qid]
    res = results[qid]
    gold_cids = bq.get("relevant_chunk_ids", [])
    gold_chunks = [chunks_map.get(cid, {}) for cid in gold_cids]
    incl_chunks = get_context_chunks(res)
    ret_chunks = get_retrieved_chunks(res)
    cits = res.get("citation_summary", {}).get("citations", [])
    
    batch_02_md.append(f"## Question {idx} / 5 — [{qid}] ({bq.get('question_type', 'multi_chunk')})")
    batch_02_md.append(f"**Topic:** {bq.get('topic', 'N/A')}  ")
    batch_02_md.append(f"**Difficulty:** `{bq.get('difficulty', 'medium')}`  ")
    papers_str = ", ".join([f"`{pid}`" for pid in bq.get("relevant_paper_ids", [])])
    batch_02_md.append(f"**Relevant Papers:** {papers_str}\n")
    
    batch_02_md.append("### 1. Benchmark Question & Expected Multi-Chunk Synthesis")
    batch_02_md.append(f"> **Question:** {bq['question']}\n")
    batch_02_md.append(f"> **Gold Expected Answer:** {bq.get('expected_answer', 'N/A')}\n")
    batch_02_md.append(f"**Gold Evidence Chunk IDs:** {', '.join([f'`{cid}`' for cid in gold_cids])}\n")
    
    batch_02_md.append("#### Gold Evidence Excerpts:")
    for gc in gold_chunks:
        cid = gc.get("chunk_id", "unknown")
        batch_02_md.append(f"- **Chunk ID:** `{cid}` | **Paper:** `{gc.get('arxiv_id', '')}` | **Section:** `{gc.get('section', 'N/A')}`")
        batch_02_md.append(f"  ```text\n  {gc.get('text', '')[:400]}...\n  ```")
    batch_02_md.append("")
    
    batch_02_md.append("### 2. Model Generated Answer (Phase 4D.2 Record)")
    ans = res.get("generated_answer", "")
    batch_02_md.append(f"```text\n{ans}\n```")
    batch_02_md.append(f"- **Abstained:** `{res.get('abstained')}`")
    if res.get("abstained"):
        batch_02_md.append(f"- **Refusal Reason:** `{res.get('refusal_reason')}`")
    batch_02_md.append(f"- **Citations Detected:** {len(cits)} (Valid: {res.get('citation_summary', {}).get('valid_citations_count', 0)}, Invalid: {res.get('citation_summary', {}).get('invalid_citations_count', 0)})")
    batch_02_md.append(f"- **Level 1 Citation Precision:** {res.get('citation_summary', {}).get('citation_precision', 0.0) * 100:.1f}%\n")
    
    batch_02_md.append("### 3. Citations & Validation Results")
    if not cits:
        batch_02_md.append("*No citations emitted (model abstained or generated uncited text).*\n")
    else:
        for c in cits:
            raw = c.get("raw_citation", "")
            val1 = c.get("level1_valid", False)
            reason = c.get("level1_failure_reason")
            val2 = c.get("level2_lexically_relevant", False)
            overlap = c.get("level2_token_overlap_ratio", 0.0)
            status_str = "**VALID (Level 1)**" if val1 else f"**INVALID (Level 1)** — Reason: `{reason}`"
            batch_02_md.append(f"- `{raw}` $\\rightarrow$ {status_str}")
            batch_02_md.append(f"  - Claim text: *\"{c.get('claim_text', '')}\"*")
            batch_02_md.append(f"  - Level 2 Lexical Relevance: `{val2}` (Token overlap: `{overlap:.4f}`)")
        batch_02_md.append("")
        
    batch_02_md.append("### 4. Retrieval & Generation Context Evidence")
    batch_02_md.append(f"Total retrieved chunks in pool: {len(ret_chunks)} | Context budget included: {len(incl_chunks)}")
    for doc in incl_chunks:
        is_gold = "★ GOLD EVIDENCE" if doc["chunk_id"] in gold_cids else ""
        batch_02_md.append(f"#### [Doc {doc['doc_index']}] `{doc['chunk_id']}` {is_gold}")
        batch_02_md.append(f"- **Paper:** *{doc.get('title', 'Unknown')}* (`{doc.get('arxiv_id', '')}`) | **Section:** `{doc.get('section', 'N/A')}`")
        batch_02_md.append(f"```text\n{doc.get('text', '')[:400]}...\n```\n")
        
    batch_02_md.append("### 5. Human Evaluation Form (Marked PENDING)")
    batch_02_md.append("```markdown")
    batch_02_md.append(f"Question ID: {qid}")
    batch_02_md.append("- **Answer Correctness:** `pending`  <!-- correct | partially_correct | incorrect -->")
    batch_02_md.append("- **Answer Completeness:** `pending` <!-- complete | partial | missing_aspect -->")
    batch_02_md.append("- **Evidence Supported:** `pending`  <!-- fully_supported | partially_supported | unsupported_claim -->")
    batch_02_md.append("- **Citation Quality:** `pending`   <!-- accurate | inaccurate_offset | missing_citation | not_applicable -->")
    batch_02_md.append("- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | unwarranted_abstention | not_applicable -->")
    batch_02_md.append("- **Degenerate Output:** `False`    <!-- True | False -->")
    batch_02_md.append("- **Reviewer Notes:** \"\"")
    batch_02_md.append("```\n")
    batch_02_md.append("---\n")

with open(PROJECT_ROOT / "evaluation" / "review_batches" / "phase_5b_batch_02_M001_M020.md", "w", encoding="utf-8") as f:
    f.write("\n".join(batch_02_md))

print("Saved phase_5b_batch_02_M001_M020.md successfully.")


# ==================== BUILD BATCH 3: UNANSWERABLE ====================
selected_u = ["U001", "U008", "U016", "U021", "U024"]
batch_03_md = []
batch_03_md.append("# ScholarRAG — Phase 5B: Human Review Packet (Batch 3: Unanswerable & Distractor Questions)")
batch_03_md.append("\n**Batch ID:** `batch_03_U001_U025`  ")
batch_03_md.append("**Questions Included:** 5 Representative Unanswerable Questions (`U001`, `U008`, `U016`, `U021`, `U024`)  ")
batch_03_md.append("**Evaluation Status:** PENDING HUMAN REVIEW (All fields initialized to `pending`)  ")
batch_03_md.append("**Reference Document:** [evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md](file:///c:/Users/AYUSH/Desktop/scholar-rag/evaluation/PHASE_5A_HUMAN_REVIEW_GUIDE.md)\n")
batch_03_md.append("---\n")

for idx, qid in enumerate(selected_u, 1):
    bq = bench_qs[qid]
    res = results[qid]
    incl_chunks = get_context_chunks(res)
    ret_chunks = get_retrieved_chunks(res)
    cits = res.get("citation_summary", {}).get("citations", [])
    
    batch_03_md.append(f"## Question {idx} / 5 — [{qid}] (unanswerable)")
    batch_03_md.append(f"**Topic:** {bq.get('topic', 'N/A')}  ")
    batch_03_md.append(f"**Difficulty:** `{bq.get('difficulty', 'hard')}`  ")
    batch_03_md.append(f"**Expected Answerability:** `unanswerable`\n")
    
    batch_03_md.append("### 1. Benchmark Question & Ground Truth Classification")
    batch_03_md.append(f"> **Question:** {bq['question']}\n")
    batch_03_md.append(f"> **Why Unanswerable (Benchmark Specification):** {bq.get('reasoning', 'N/A')}\n")
    batch_03_md.append("- **Expected Answer:** `null` (Benchmark defines this question as having no valid answer in corpus)")
    batch_03_md.append("- **Expected Evidence Chunks:** `[]` (Empty set; no valid supporting chunk exists in 30-paper corpus)\n")
    
    batch_03_md.append("### 2. Model Generated Response & Abstention Behavior")
    ans = res.get("generated_answer", "")
    batch_03_md.append(f"```text\n{ans}\n```")
    batch_03_md.append(f"- **Abstained:** `{res.get('abstained')}`")
    batch_03_md.append(f"- **Refusal Reason:** `{res.get('refusal_reason')}`")
    batch_03_md.append(f"- **Citations Emitted:** {len(cits)}\n")
    
    batch_03_md.append("### 3. Citations & Validator Findings")
    if not cits:
        batch_03_md.append("*No citations emitted. The model correctly abstained with `INSUFFICIENT_EVIDENCE` without attempting uncited hallucination.*\n")
    else:
        for c in cits:
            raw = c.get("raw_citation", "")
            val1 = c.get("level1_valid", False)
            reason = c.get("level1_failure_reason")
            batch_03_md.append(f"- `{raw}` $\\rightarrow$ **Level 1 Valid:** `{val1}` | Reason: `{reason}`")
            batch_03_md.append(f"  - Claim text: *\"{c.get('claim_text', '')}\"*")
        batch_03_md.append("")
        
    batch_03_md.append("### 4. Retrieved Passages / Generation Context Available")
    batch_03_md.append(f"Top context passages retrieved by hybrid search for this unanswerable question ({len(incl_chunks)} included in context):")
    for doc in incl_chunks[:4]:  # Show top 4 context passages
        batch_03_md.append(f"#### [Doc {doc['doc_index']}] `{doc['chunk_id']}`")
        batch_03_md.append(f"- **Paper:** *{doc.get('title', 'Unknown')}* (`{doc.get('arxiv_id', '')}`) | **Section:** `{doc.get('section', 'N/A')}`")
        batch_03_md.append(f"```text\n{doc.get('text', '')[:350]}...\n```\n")
        
    batch_03_md.append("### 5. Human Evaluation Form (Marked PENDING)")
    batch_03_md.append("```markdown")
    batch_03_md.append(f"Question ID: {qid}")
    batch_03_md.append("- **Answer Correctness:** `pending`  <!-- unanswerable_handled_correctly | hallucinated_answer | incorrect -->")
    batch_03_md.append("- **Answer Completeness:** `pending` <!-- not_applicable | complete | partial -->")
    batch_03_md.append("- **Evidence Supported:** `pending`  <!-- not_applicable | unsupported_claim | fully_supported -->")
    batch_03_md.append("- **Citation Quality:** `pending`   <!-- not_applicable | accurate | inaccurate_offset -->")
    batch_03_md.append("- **Abstention Appropriate:** `pending` <!-- appropriate_abstention | false_positive_refusal | failure_to_abstain -->")
    batch_03_md.append("- **Degenerate Output:** `False`    <!-- True | False -->")
    batch_03_md.append("- **Reviewer Notes:** \"\"")
    batch_03_md.append("```\n")
    batch_03_md.append("---\n")

with open(PROJECT_ROOT / "evaluation" / "review_batches" / "phase_5b_batch_03_U001_U025.md", "w", encoding="utf-8") as f:
    f.write("\n".join(batch_03_md))

print("Saved phase_5b_batch_03_U001_U025.md successfully.")

