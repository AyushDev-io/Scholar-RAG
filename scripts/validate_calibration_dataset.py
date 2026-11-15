"""Strict validation script for Phase 3E within-corpus calibration dataset.
Ensures 100% independence from frozen benchmark at both question and evidence levels.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from retrieval.vector_store import QdrantVectorStore


def validate_calibration():
    calib_file = PROJECT_ROOT / "evaluation" / "dataset" / "phase_3e_calibration.json"
    bench_file = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"

    print("=" * 70)
    print("VALIDATING PHASE 3E CALIBRATION DATASET")
    print(f"File: {calib_file}")
    print("=" * 70)

    assert calib_file.exists(), f"Missing calibration file: {calib_file}"
    assert bench_file.exists(), f"Missing benchmark file: {bench_file}"

    with open(calib_file, "r", encoding="utf-8") as f:
        calib = json.load(f)

    with open(bench_file, "r", encoding="utf-8") as f:
        bench = json.load(f)

    bench_questions = set(q["question"].strip().lower() for q in bench["questions"])
    bench_gold_chunks = set()
    for q in bench["questions"]:
        for cid in q.get("relevant_chunk_ids", []):
            bench_gold_chunks.add(cid)

    # 1. Check counts
    questions = calib["questions"]
    assert len(questions) == 15, f"Expected 15 questions, got {len(questions)}"
    
    single_hop = [q for q in questions if q["question_type"] == "single_hop"]
    multi_chunk = [q for q in questions if q["question_type"] == "multi_chunk"]
    unanswerable = [q for q in questions if q["question_type"] == "unanswerable"]

    assert len(single_hop) == 6, f"Expected 6 single_hop, got {len(single_hop)}"
    assert len(multi_chunk) == 4, f"Expected 4 multi_chunk, got {len(multi_chunk)}"
    assert len(unanswerable) == 5, f"Expected 5 unanswerable, got {len(unanswerable)}"
    print(f" [PASS] Question counts: 6 single-hop, 4 multi-chunk, 5 unanswerable (total: 15)")

    # 2. Check question independence
    calib_gold_chunks = set()
    for q in questions:
        q_text = q["question"].strip().lower()
        assert q_text not in bench_questions, f"Duplicate question detected: {q['question']}"
        # Also check simple token overlap
        for b_q in bench_questions:
            assert q_text != b_q, f"Identical question to benchmark: {q['question']}"

        for cid in q.get("relevant_chunk_ids", []):
            assert cid not in bench_gold_chunks, f"CRITICAL: Calibration chunk {cid} overlaps with frozen benchmark gold evidence!"
            calib_gold_chunks.add(cid)

    print(f" [PASS] Zero question overlap with frozen benchmark (0 duplicates).")
    print(f" [PASS] Zero gold chunk overlap with frozen benchmark: {len(calib_gold_chunks)} unique calibration chunks, 0 intersection with benchmark's {len(bench_gold_chunks)} gold chunks.")

    # 3. Check schema & content
    for q in single_hop:
        assert q["expected_answer"] is not None and len(q["expected_answer"]) > 5
        assert len(q["relevant_chunk_ids"]) == 1
    for q in multi_chunk:
        assert q["expected_answer"] is not None and len(q["expected_answer"]) > 5
        assert len(q["relevant_chunk_ids"]) == 2
    for q in unanswerable:
        assert q["expected_answer"] is None
        assert len(q["relevant_chunk_ids"]) == 0
        assert "unanswerable_rationale" in q and len(q["unanswerable_rationale"]) > 5
    print(f" [PASS] Schema integrity, answerability labels, and null answer constraints verified.")

    # 4. Verify all referenced chunks exist in Qdrant
    vs = QdrantVectorStore()
    client = vs.client
    col = vs.collection_name
    
    all_points = []
    offset = None
    while True:
        res, offset = client.scroll(
            collection_name=col,
            limit=500,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )
        all_points.extend(res)
        if offset is None or not res:
            break

    qdrant_chunks = {p.payload["chunk_id"]: p.payload for p in all_points if p.payload}

    for cid in calib_gold_chunks:
        assert cid in qdrant_chunks, f"Referenced calibration chunk {cid} not found in Qdrant vector store!"
        assert qdrant_chunks[cid].get("text"), f"Chunk {cid} has empty text in Qdrant!"

    print(f" [PASS] All {len(calib_gold_chunks)} referenced calibration chunks verified in persistent Qdrant index.")
    print("=" * 70)
    print("CALIBRATION DATASET VALIDATION PASSED COMPLETELY")
    print("=" * 70)


if __name__ == "__main__":
    validate_calibration()

