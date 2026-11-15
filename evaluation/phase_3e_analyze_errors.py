"""Phase 3E: Error Analysis and Robustness Script.
Analyzes difficult cases (U016, U021, U015, U019, U025, M010, M001) in detail.
Generates evaluation/results/phase_3e_error_analysis.json.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def analyze_errors():
    per_q_path = PROJECT_ROOT / "evaluation" / "results" / "phase_3e_per_question_results.json"
    with open(per_q_path, "r", encoding="utf-8") as f:
        per_q = json.load(f)

    target_ids = ["U016", "U021", "U015", "U019", "U025", "M010", "M001"]
    
    error_cases = []

    case_metadata = {
        "U016": {
            "failure_category": "False Acceptance via Hyperparameter Omission",
            "technical_explanation": (
                "The query requests exact numerical learning rate and weight decay values used to fine-tune TabPFN on impact sensitivity. "
                "Paper 2611.14462 discusses TabPFN fine-tuning extensively, but omits the exact numerical learning rate for that run. "
                "The Cross-Encoder assigns a very high relevance logit (+4.2235) to chunks discussing TabPFN fine-tuning because the topical "
                "overlap is genuine, causing a False Acceptance under ce_top1 threshold (0.9833)."
            ),
            "remedy_stage": "Phase 4 Generation Guardrail: LLM verification must verify that exact requested entity exists in retrieved text."
        },
        "U021": {
            "failure_category": "False Acceptance via Chimera False-Premise",
            "technical_explanation": (
                "The query constructs a false premise by blending MaLoRA's margin perspective with speculative decoding REAL loss. "
                "The retriever pulls in chunks from the REAL loss paper (2611.14399) discussing acceptance lengths. "
                "Because the retrieved passages describe speculative decoding acceptance lengths in detail, the Cross-Encoder assigns "
                "a high logit (+3.7690), falsely accepting the question despite the premise being invalid."
            ),
            "remedy_stage": "Phase 4 Generation Guardrail: Prompt instruction must instruct generator to reject blended/unsupported premises."
        },
        "U015": {
            "failure_category": "False Acceptance via Missing Prompt Artifact",
            "technical_explanation": (
                "The query asks for specific prompt templates used by Claude 3.5 Sonnet to select tables in text-to-SQL. "
                "Paper 2611.14477 discusses table selection by LLMs, but never provides the literal prompt template text in the paper. "
                "The Cross-Encoder scores the table selection discussion highly (+3.5028), leading to False Acceptance."
            ),
            "remedy_stage": "Phase 4 Generation Guardrail: Generator must recognize missing textual artifacts."
        },
        "U019": {
            "failure_category": "Borderline Threshold Decision (Near Boundary)",
            "technical_explanation": (
                "The query asks for candidate grid resolution and search bounds when tuning MaLoRA's scaling factor s*. "
                "Tuning s* is real, but exact search bounds are omitted. The Cross-Encoder assigns +0.3370. "
                "Under the frozen calibration threshold tau=0.9833, U019 is CORRECTLY REJECTED (True Rejection, +0.3370 < 0.9833). "
                "However, under a naive zero-logit threshold, it would have been accepted."
            ),
            "remedy_stage": "Calibrated abstention threshold successfully catches this borderline case."
        },
        "U025": {
            "failure_category": "Clean Abstention Success",
            "technical_explanation": (
                "The query asks for exact probability distribution and random seeds for TorchCurves spline initialization against EfficientKAN. "
                "The retrieved chunks discussing TorchCurves achieve negative cross-encoder logits (top-1 = -1.4456). "
                "All signals (Dense, BM25, CE) strongly agree to abstain, producing a clean True Rejection."
            ),
            "remedy_stage": "Retrieval reliability layer functions as intended."
        },
        "M010": {
            "failure_category": "False Rejection via Extreme Technical Vocabulary",
            "technical_explanation": (
                "M010 is an answerable multi-chunk synthesis question regarding Earlybird and AETHER tokenization. "
                "The top retrieved chunk is a gold chunk (2611.14421#c4), but its Cross-Encoder score is -0.4465. "
                "Under the frozen ce_top1 threshold (0.9833), M010 is FALSELY REJECTED (False Rejection). "
                "This occurs because AETHER and Earlybird use highly specialized streaming vocabulary that the general MiniLM cross-encoder "
                "undervalues relative to generic NLP texts."
            ),
            "remedy_stage": "Hybrid RRF without cross-encoder abstention is required to avoid losing specialized answerable queries."
        },
        "M001": {
            "failure_category": "Evidence Chunk Displacement after Reranking",
            "technical_explanation": (
                "M001 requires two gold chunks from REAL loss (2611.14399#c7 and c13). "
                "In Hybrid RRF top-10, both chunks are retrieved (rank 1 and rank 10), giving Complete Evidence Set = 1.0. "
                "However, the Cross-Encoder scores single-passage distractors slightly higher, pushing the second gold chunk to rank 11. "
                "Consequently, complete evidence set drops to 0.0 at k=10 after reranking."
            ),
            "remedy_stage": "Output context expansion to k=10 in pure Hybrid RRF or preserving top-20 candidate pool."
        }
    }

    q_lookup = {q["question_id"]: q for q in per_q}

    for qid in target_ids:
        q_data = q_lookup.get(qid)
        if not q_data:
            continue
        meta = case_metadata.get(qid, {})
        entry = {
            "question_id": qid,
            "question_type": q_data["question_type"],
            "question": q_data["question"],
            "is_answerable": q_data["is_answerable"],
            "gold_chunk_ids": q_data["gold_chunk_ids"],
            "failure_category": meta.get("failure_category"),
            "signals": q_data["signals"],
            "abstention_decisions": q_data["abstention_decisions"],
            "adaptive_routing": q_data["adaptive_routing"],
            "top3_retrieved_chunks": {
                "hybrid": q_data["retrieved_chunk_ids"]["hybrid_top10"][:3],
                "cross_encoder": q_data["retrieved_chunk_ids"]["ce_top10"][:3]
            },
            "technical_explanation": meta.get("technical_explanation"),
            "remedy_stage": meta.get("remedy_stage")
        }
        error_cases.append(entry)

    out_file = PROJECT_ROOT / "evaluation" / "results" / "phase_3e_error_analysis.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"error_cases": error_cases}, f, indent=2)

    print(f"Error analysis written to: {out_file}")


if __name__ == "__main__":
    analyze_errors()

