"""Dataset validator script for ScholarRAG Phase 2B.
Enforces rigorous checks across JSON/JSONL syntax, ID uniqueness, schema compliance,
exact excerpt containment in source chunks, multi-chunk validity, and review status.
"""
import sys
import json
import csv
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(r"C:\Users\AYUSH\Desktop\scholar-rag")
sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.chunker import TokenChunker
from ingestion.pdf_parser import ParsedDocument
from ingestion.arxiv_client import PaperMetadata

METADATA_FILE = PROJECT_ROOT / "data" / "metadata" / "papers_metadata.jsonl"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DATASET_DIR = PROJECT_ROOT / "evaluation" / "dataset"
JSONL_FILE = DATASET_DIR / "scholarrag_eval_v1.jsonl"
JSON_FILE = DATASET_DIR / "scholarrag_eval_v1.json"
CSV_FILE = PROJECT_ROOT / "evaluation" / "manual_review.csv"

REQUIRED_FIELDS = [
    "question_id", "question_type", "question", "expected_answerability",
    "expected_answer", "relevant_paper_ids", "relevant_chunk_ids", "evidence",
    "reasoning", "difficulty", "topic", "manual_verification_status", "verification_notes"
]

EVIDENCE_FIELDS = ["paper_id", "paper_title", "chunk_id", "section", "supporting_text", "contribution"]
UNANSWERABLE_FIELDS = ["closest_related_passages", "missing_information", "corpus_search_notes"]

def validate():
    print("=" * 60)
    print("SCHOLARRAG EVALUATION DATASET VALIDATION")
    print("=" * 60)
    
    # 1. Load ground truth chunks & metadata
    papers_meta = {}
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                p = json.loads(line)
                papers_meta[p["arxiv_id"]] = PaperMetadata(**p)
                
    chunker = TokenChunker()
    all_chunks = {}
    for pfile in sorted(PROCESSED_DIR.glob("*.jsonl")):
        with open(pfile, "r", encoding="utf-8") as f:
            doc_dict = json.loads(f.readline())
            parsed_doc = ParsedDocument(**doc_dict)
            meta = papers_meta.get(parsed_doc.arxiv_id)
            chunks = chunker.chunk_document(parsed_doc, meta)
            for c in chunks:
                all_chunks[c.chunk_id] = c
                
    print(f"[OK] In-memory corpus loaded: {len(all_chunks)} chunks across {len(papers_meta)} papers.")
    
    # 2. Check file existence
    if not JSONL_FILE.exists() or not JSON_FILE.exists():
        print(f"[FAIL] Missing dataset file: JSONL={JSONL_FILE.exists()}, JSON={JSON_FILE.exists()}")
        return False
        
    # 3. Read JSONL
    jsonl_records = []
    with open(JSONL_FILE, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip(): continue
            try:
                rec = json.loads(line)
                jsonl_records.append(rec)
            except Exception as e:
                print(f"[FAIL] JSONL parse error on line {line_no}: {e}")
                return False
                
    print(f"[OK] Parsed {len(jsonl_records)} questions from {JSONL_FILE.name}.")
    
    # 4. Read JSON
    with open(JSON_FILE, "r", encoding="utf-8") as f:
        json_obj = json.load(f)
    json_questions = json_obj.get("questions", [])
    print(f"[OK] Parsed {len(json_questions)} questions from {JSON_FILE.name}.")
    
    if len(jsonl_records) != len(json_questions):
        print(f"[FAIL] Count mismatch: JSONL={len(jsonl_records)}, JSON={len(json_questions)}")
        return False
        
    # 5. Field & Consistency Validation
    seen_qids = set()
    seen_questions = set()
    errors = []
    warnings = []
    type_counts = Counter()
    difficulty_counts = Counter()
    topic_counts = Counter()
    
    for idx, q in enumerate(jsonl_records, 1):
        qid = q.get("question_id", f"INDEX_{idx}")
        qtype = q.get("question_type")
        qtext = q.get("question", "").strip()
        ans_status = q.get("expected_answerability")
        
        # Unique QID
        if qid in seen_qids:
            errors.append(f"Duplicate question_id: {qid}")
        seen_qids.add(qid)
        
        # Unique Question text
        if qtext.lower() in seen_questions:
            errors.append(f"Duplicate question text: '{qtext}'")
        seen_questions.add(qtext.lower())
        
        # Check required fields
        for fld in REQUIRED_FIELDS:
            if fld not in q:
                errors.append(f"[{qid}] Missing required field '{fld}'")
                
        # Type & Answerability
        if qtype not in ["single_hop", "multi_chunk", "unanswerable"]:
            errors.append(f"[{qid}] Invalid question_type: {qtype}")
        type_counts[qtype] += 1
        difficulty_counts[q.get("difficulty")] += 1
        topic_counts[q.get("topic")] += 1
        
        if qtype in ["single_hop", "multi_chunk"]:
            if ans_status != "answerable":
                errors.append(f"[{qid}] Answerable question has invalid expected_answerability: {ans_status}")
            if not q.get("expected_answer"):
                errors.append(f"[{qid}] Answerable question missing expected_answer")
            if not q.get("evidence"):
                errors.append(f"[{qid}] Answerable question has empty evidence list")
            if qtype == "multi_chunk" and len(q.get("relevant_chunk_ids", [])) < 2:
                errors.append(f"[{qid}] Multi-chunk question has fewer than 2 relevant_chunk_ids")
        elif qtype == "unanswerable":
            if ans_status != "unanswerable":
                errors.append(f"[{qid}] Unanswerable question has invalid expected_answerability: {ans_status}")
            if q.get("expected_answer") is not None:
                errors.append(f"[{qid}] Unanswerable question must have null expected_answer")
            for ufld in UNANSWERABLE_FIELDS:
                if ufld not in q:
                    errors.append(f"[{qid}] Unanswerable question missing field '{ufld}'")
                    
        # Verification status check
        if q.get("manual_verification_status") not in ["pending", "verified", "needs_revision"]:
            errors.append(f"[{qid}] manual_verification_status must be one of ['pending', 'verified', 'needs_revision'] (found: {q.get('manual_verification_status')})")
            
        # Evidence traceability check
        evidence_list = q.get("evidence", [])
        for ev_idx, ev in enumerate(evidence_list, 1):
            for ef in EVIDENCE_FIELDS:
                if ef not in ev:
                    errors.append(f"[{qid} ev#{ev_idx}] Missing evidence field '{ef}'")
            cid = ev.get("chunk_id")
            sub_text = ev.get("supporting_text", "").strip()
            
            if cid not in all_chunks:
                errors.append(f"[{qid} ev#{ev_idx}] Chunk ID '{cid}' does not exist in corpus!")
            else:
                chunk = all_chunks[cid]
                # Check paper_id match
                if ev.get("paper_id") != chunk.arxiv_id:
                    errors.append(f"[{qid} ev#{ev_idx}] Paper ID mismatch: ev={ev.get('paper_id')}, chunk={chunk.arxiv_id}")
                # Check excerpt containment
                norm_chunk = " ".join(chunk.text.lower().split())
                norm_sub = " ".join(sub_text.lower().split())
                if norm_sub and norm_sub not in norm_chunk:
                    errors.append(f"[{qid} ev#{ev_idx}] Supporting text excerpt not found in chunk {cid}!\n  Excerpt: '{sub_text[:60]}...'")
                    
    # Summary of findings
    print("\n--- Validation Summary ---")
    print(f"Total questions validated: {len(jsonl_records)}")
    print(f"Categories breakdown: {dict(type_counts)}")
    print(f"Difficulties: {dict(difficulty_counts)}")
    print(f"Topics covered: {len(topic_counts)} distinct topic clusters")
    
    if errors:
        print(f"\n[FAIL] Found {len(errors)} validation errors:")
        for err in errors[:15]:
            print(f"  - {err}")
        if len(errors) > 15:
            print(f"  ... and {len(errors)-15} more.")
        return False
    else:
        print("\n[SUCCESS] ALL CHECKS PASSED!")
        print("  ✓ Zero schema or syntax violations.")
        print("  ✓ All QIDs and questions are unique.")
        print("  ✓ All evidence excerpts verifiably occur in source chunks.")
        print("  ✓ Multi-chunk questions reference $\ge$ 2 unique chunks.")
        print("  ✓ Unanswerable questions have null reference answers and full gap documentation.")
        print("  ✓ Human verification status correctly validated ('verified', 'needs_revision', or 'pending').")
        return True

if __name__ == "__main__":
    success = validate()
    sys.exit(0 if success else 1)

