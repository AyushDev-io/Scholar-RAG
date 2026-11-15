"""Phase 3E: Calibration script for abstention thresholds and adaptive routing policies.
Operates STRICTLY on the 15-question calibration dataset (evaluation/dataset/phase_3e_calibration.json).
Outputs the frozen calibration thresholds to be evaluated on the 75-question frozen benchmark.
"""
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import get_settings
from retrieval.bm25_retriever import BM25Retriever, get_bm25_retriever
from retrieval.cross_encoder_reranker import CrossEncoderReranker
from retrieval.dense_retriever import DenseRetriever, RetrievedChunk
from retrieval.embedder import BGEEmbedder
from retrieval.hybrid_retriever import HybridRetriever, reciprocal_rank_fusion
from retrieval.vector_store import QdrantVectorStore


def compute_confusion_matrix(y_true: List[int], y_score: List[float], threshold: float) -> Dict[str, Any]:
    """
    y_true: 1 for answerable, 0 for unanswerable
    Decision rule: ACCEPT if score >= threshold else ABSTAIN (reject)
    TA: Answerable accepted (y=1, score >= threshold)
    FR: Answerable rejected (y=1, score < threshold)
    TR: Unanswerable rejected (y=0, score < threshold)
    FA: Unanswerable accepted (y=0, score >= threshold)
    """
    ta, fr, tr, fa = 0, 0, 0, 0
    for y, s in zip(y_true, y_score):
        accepted = (s >= threshold)
        if y == 1:
            if accepted:
                ta += 1
            else:
                fr += 1
        else:
            if accepted:
                fa += 1
            else:
                tr += 1

    n_ans = ta + fr
    n_unans = tr + fa
    total = n_ans + n_unans

    tar = (ta / n_ans) if n_ans > 0 else 0.0
    frr = (fr / n_ans) if n_ans > 0 else 0.0
    trr = (tr / n_unans) if n_unans > 0 else 0.0
    far = (fa / n_unans) if n_unans > 0 else 0.0

    balanced_acc = (tar + trr) / 2.0
    unans_prec = (tr / (tr + fr)) if (tr + fr) > 0 else 0.0
    unans_rec = trr
    unans_f1 = (2 * unans_prec * unans_rec / (unans_prec + unans_rec)) if (unans_prec + unans_rec) > 0 else 0.0

    coverage = (ta + fa) / total if total > 0 else 0.0
    selective_risk = (fa / (ta + fa)) if (ta + fa) > 0 else 0.0

    return {
        "threshold": round(threshold, 4),
        "counts": {"TA": ta, "FR": fr, "TR": tr, "FA": fa, "total": total},
        "rates": {
            "TAR": round(tar, 4),
            "FRR": round(frr, 4),
            "TRR": round(trr, 4),
            "FAR": round(far, 4),
            "balanced_accuracy": round(balanced_acc, 4),
            "unanswerable_precision": round(unans_prec, 4),
            "unanswerable_recall": round(unans_rec, 4),
            "unanswerable_f1": round(unans_f1, 4),
            "coverage": round(coverage, 4),
            "selective_risk": round(selective_risk, 4)
        }
    }


def calibrate_thresholds(y_true: List[int], scores: List[float]) -> Dict[str, Any]:
    """Sweeps unique score midpoints to find threshold maximizing balanced accuracy."""
    sorted_unique = sorted(list(set(scores)))
    candidates = []
    # Add boundary values
    candidates.append(sorted_unique[0] - 1e-4)
    for i in range(len(sorted_unique) - 1):
        candidates.append((sorted_unique[i] + sorted_unique[i + 1]) / 2.0)
    candidates.append(sorted_unique[-1] + 1e-4)

    best_thresh = candidates[0]
    best_cm = None
    best_score = -1.0

    for th in candidates:
        cm = compute_confusion_matrix(y_true, scores, th)
        # Primary objective: balanced accuracy, secondary: higher coverage
        bacc = cm["rates"]["balanced_accuracy"]
        cov = cm["rates"]["coverage"]
        score_metric = bacc + 0.001 * cov
        if score_metric > best_score:
            best_score = score_metric
            best_thresh = th
            best_cm = cm

    return best_cm


def run_calibration():
    calib_path = PROJECT_ROOT / "evaluation" / "dataset" / "phase_3e_calibration.json"
    with open(calib_path, "r", encoding="utf-8") as f:
        calib_data = json.load(f)

    questions = calib_data["questions"]
    print("=" * 70)
    print("PHASE 3E: CALIBRATING RETRIEVAL SIGNALS ON 15 CALIBRATION QUESTIONS")
    print("=" * 70)

    # Initialize components
    embedder = BGEEmbedder(query_instruction="")
    vector_store = QdrantVectorStore(vector_size=embedder.dimension)
    bm25 = get_bm25_retriever(vector_store=vector_store)
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

    dense_scores = []
    bm25_scores = []
    rrf_scores = []
    ce_top1_scores = []
    ce_margin_scores = []
    rrf_spreads = []       # Rank spread between dense and sparse
    y_true = []

    per_q_calib = []

    for q in questions:
        qid = q["question_id"]
        q_text = q["question"]
        is_ans = 1 if q["question_type"] in ["single_hop", "multi_chunk"] else 0
        y_true.append(is_ans)

        # 1. Dense retrieval
        q_vec = embedder.embed_query(q_text)
        dense_raw = vector_store.search(q_vec, top_k=20, score_threshold=None, exclude_sections=["References"])
        dense_chunks = [RetrievedChunk.from_search_result(r) for r in dense_raw]
        s_dense = dense_chunks[0].similarity_score if dense_chunks else 0.0

        # 2. BM25 retrieval
        sparse_chunks = bm25.retrieve(q_text, top_k=20)
        s_bm25 = getattr(sparse_chunks[0], "bm25_score", 0.0) if sparse_chunks else 0.0

        # 3. Hybrid RRF fusion
        fused = reciprocal_rank_fusion(dense_chunks, sparse_chunks, rrf_k=60, top_k=20)
        s_rrf = getattr(fused[0], "rrf_score", 0.0) if fused else 0.0

        # Spread: absolute difference in rank between dense and sparse for top-1 candidate
        top1_dense_rank = getattr(fused[0], "dense_rank", 20) or 20
        top1_sparse_rank = getattr(fused[0], "sparse_rank", 20) or 20
        rank_spread = abs(top1_dense_rank - top1_sparse_rank)

        # 4. Cross-Encoder reranking
        ce_reranked = reranker.rerank(q_text, fused[:20], top_k=10)
        s_ce1 = getattr(ce_reranked[0], "cross_encoder_score", -10.0) if len(ce_reranked) > 0 else -10.0
        s_ce2 = getattr(ce_reranked[1], "cross_encoder_score", -10.0) if len(ce_reranked) > 1 else -10.0
        s_margin = s_ce1 - s_ce2

        dense_scores.append(s_dense)
        bm25_scores.append(s_bm25)
        rrf_scores.append(s_rrf)
        ce_top1_scores.append(s_ce1)
        ce_margin_scores.append(s_margin)
        rrf_spreads.append(rank_spread)

        per_q_calib.append({
            "question_id": qid,
            "question_type": q["question_type"],
            "is_answerable": is_ans,
            "s_dense": round(float(s_dense), 4),
            "s_bm25": round(float(s_bm25), 4),
            "s_rrf": round(float(s_rrf), 6),
            "s_ce1": round(float(s_ce1), 4),
            "s_margin": round(float(s_margin), 4),
            "rank_spread": rank_spread
        })

    print(f"Collected signals for {len(questions)} calibration questions.")

    # Sweep and tune thresholds
    calib_results = {
        "dense_cosine": calibrate_thresholds(y_true, dense_scores),
        "bm25": calibrate_thresholds(y_true, bm25_scores),
        "hybrid_rrf": calibrate_thresholds(y_true, rrf_scores),
        "ce_top1": calibrate_thresholds(y_true, ce_top1_scores),
        "ce_margin": calibrate_thresholds(y_true, ce_margin_scores)
    }

    # Calibrate Adaptive Policies:
    # Policy A (Fast Adaptive - No CE):
    # Rule: If dense similarity is high (>= tau_fast) AND rank_spread <= spread_thresh, evidence is concentrated in rank 1-3 -> Top 5.
    # Otherwise, ambiguous/multi-chunk query -> Top 10.
    # We calibrate tau_fast and spread_thresh on calibration answerables:
    ans_dense_scores = [dense_scores[i] for i, y in enumerate(y_true) if y == 1]
    ans_spreads = [rrf_spreads[i] for i, y in enumerate(y_true) if y == 1]
    tau_fast = round(float(sum(ans_dense_scores) / len(ans_dense_scores)), 4)
    # Threshold for fast policy: top-5 if s_dense >= tau_fast and rank_spread <= 2, else top-10.
    policy_a_params = {
        "dense_sim_threshold": tau_fast,
        "max_rank_spread": 2,
        "rule_description": f"Return Top-5 if s_dense >= {tau_fast} and abs(dense_rank - sparse_rank) <= 2, else return Top-10."
    }

    # Policy B (Cross-Encoder Adaptive):
    # Rule: If CE top-1 logit is very high and margin is wide (decay > 2.0 logits between rank 1 and rank 3), evidence is top-heavy -> Top 5.
    # If margin is narrow (s_ce1 - s_ce3 <= 2.0), multiple evidence chunks may be present -> Top 10.
    policy_b_params = {
        "ce_decay_threshold": 2.0,
        "rule_description": "Return Top-5 if (ce_score_rank1 - ce_score_rank3) > 2.0, else return Top-10."
    }

    frozen_calibrated_settings = {
        "dataset": "phase_3e_calibration_v1",
        "num_calibration_questions": len(questions),
        "abstention_thresholds": {
            "dense_cosine": calib_results["dense_cosine"]["threshold"],
            "bm25": calib_results["bm25"]["threshold"],
            "hybrid_rrf": calib_results["hybrid_rrf"]["threshold"],
            "ce_top1": calib_results["ce_top1"]["threshold"],
            "ce_margin": calib_results["ce_margin"]["threshold"]
        },
        "calibration_performance": calib_results,
        "adaptive_policy_a_fast": policy_a_params,
        "adaptive_policy_b_ce": policy_b_params,
        "per_question_calibration": per_q_calib
    }

    out_file = PROJECT_ROOT / "evaluation" / "results" / "phase_3e_calibration_frozen_params.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(frozen_calibrated_settings, f, indent=2)

    print("\n" + "=" * 70)
    print("CALIBRATION COMPLETED SUCCESSFULLY. FROZEN THRESHOLDS:")
    for sig, res in calib_results.items():
        th = res["threshold"]
        rates = res["rates"]
        print(f"  - {sig:<15}: tau={th:<8} | Balanced Acc: {rates['balanced_accuracy']:.4f} | TAR: {rates['TAR']:.4f} | TRR: {rates['TRR']:.4f} | Coverage: {rates['coverage']:.4f}")
    print(f"\nPolicy A Fast: {policy_a_params['rule_description']}")
    print(f"Policy B CE:   {policy_b_params['rule_description']}")
    print(f"Saved frozen settings to: {out_file}")
    print("=" * 70)

    return frozen_calibrated_settings


if __name__ == "__main__":
    run_calibration()

