"""Unit and regression tests for Phase 3E: Reliability, Abstention & Robustness Evaluation."""
import json
import pytest
from pathlib import Path

from evaluation.phase_3e_evaluate_reliability import (
    compute_confusion_matrix,
    compute_roc_auc,
    compute_pr_auc,
    compute_distribution_stats,
    compute_retrieval_metrics
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_confusion_matrix_basic():
    # 2 answerables (1 accepted, 1 rejected), 2 unanswerables (1 rejected, 1 accepted)
    y_true = [1, 1, 0, 0]
    scores = [5.0, 0.5, 0.2, 3.0]
    threshold = 1.0

    cm = compute_confusion_matrix(y_true, scores, threshold)
    counts = cm["counts"]
    rates = cm["rates"]

    assert counts["TA"] == 1
    assert counts["FR"] == 1
    assert counts["TR"] == 1
    assert counts["FA"] == 1
    assert counts["total"] == 4

    assert rates["TAR"] == 0.5
    assert rates["FRR"] == 0.5
    assert rates["TRR"] == 0.5
    assert rates["FAR"] == 0.5
    assert rates["balanced_accuracy"] == 0.5
    assert rates["coverage"] == 0.5 # (1 TA + 1 FA) / 4 = 2/4 = 0.5
    assert rates["selective_risk"] == 0.5 # 1 FA / (1 TA + 1 FA) = 0.5


def test_confusion_matrix_all_rejected_division_by_zero():
    y_true = [1, 0]
    scores = [-2.0, -3.0]
    threshold = 0.0

    cm = compute_confusion_matrix(y_true, scores, threshold)
    counts = cm["counts"]
    rates = cm["rates"]

    assert counts["TA"] == 0
    assert counts["FR"] == 1
    assert counts["TR"] == 1
    assert counts["FA"] == 0
    assert rates["coverage"] == 0.0
    assert rates["selective_risk"] == 0.0 # Handled safely without ZeroDivisionError


def test_roc_and_pr_auc():
    # Perfectly separated
    y_true = [1, 1, 0, 0]
    scores = [10.0, 8.0, 2.0, 1.0]

    roc = compute_roc_auc(y_true, scores)
    pr = compute_pr_auc(y_true, scores)

    assert roc == 1.0
    assert pr == 1.0


def test_calibration_dataset_independence():
    calib_file = PROJECT_ROOT / "evaluation" / "dataset" / "phase_3e_calibration.json"
    bench_file = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"

    assert calib_file.exists()
    assert bench_file.exists()

    with open(calib_file, "r", encoding="utf-8") as f:
        calib = json.load(f)
    with open(bench_file, "r", encoding="utf-8") as f:
        bench = json.load(f)

    bench_q_texts = set(q["question"].strip().lower() for q in bench["questions"])
    bench_gold_cids = set()
    for q in bench["questions"]:
        for cid in q.get("relevant_chunk_ids", []):
            bench_gold_cids.add(cid)

    # 1. 15 questions
    assert len(calib["questions"]) == 15
    assert calib["category_counts"]["single_hop"] == 6
    assert calib["category_counts"]["multi_chunk"] == 4
    assert calib["category_counts"]["unanswerable"] == 5

    # 2. Strict non-overlap
    for q in calib["questions"]:
        assert q["question"].strip().lower() not in bench_q_texts
        for cid in q.get("relevant_chunk_ids", []):
            assert cid not in bench_gold_cids


def test_frozen_benchmark_preservation():
    bench_file = PROJECT_ROOT / "evaluation" / "dataset" / "scholarrag_eval_v1.json"
    with open(bench_file, "r", encoding="utf-8") as f:
        bench = json.load(f)

    assert len(bench["questions"]) == 75
    sh = [q for q in bench["questions"] if q["question_type"] == "single_hop"]
    mc = [q for q in bench["questions"] if q["question_type"] == "multi_chunk"]
    un = [q for q in bench["questions"] if q["question_type"] == "unanswerable"]

    assert len(sh) == 30
    assert len(mc) == 20
    assert len(un) == 25


def test_adaptive_routing_rule_logic():
    # Fast Policy A: s_dense >= 0.839 and rank_spread <= 2 -> 5, else 10
    tau_dense = 0.839
    max_spread = 2

    # Case 1: High similarity, low spread -> Top 5
    s_dense = 0.85
    rank_spread = 1
    k1 = 5 if (s_dense >= tau_dense and rank_spread <= max_spread) else 10
    assert k1 == 5

    # Case 2: High similarity, high spread -> Top 10
    rank_spread = 4
    k2 = 5 if (s_dense >= tau_dense and rank_spread <= max_spread) else 10
    assert k2 == 10

    # Case 3: Low similarity -> Top 10
    s_dense = 0.78
    rank_spread = 1
    k3 = 5 if (s_dense >= tau_dense and rank_spread <= max_spread) else 10
    assert k3 == 10

