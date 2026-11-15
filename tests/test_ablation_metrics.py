"""Unit and regression tests for Phase 3D retrieval ablation metrics and evaluation harness."""
import pytest
from scripts.run_phase_3d_ablation import (
    compute_metrics_for_question,
    aggregate_group_metrics,
    calc_stats,
    analyze_unanswerable,
    BGE_INSTRUCTION
)


def test_compute_metrics_single_hop():
    gold = ["c1"]
    retrieved = ["c1", "c2", "c3"]
    res = compute_metrics_for_question(gold, retrieved, ks=[1, 3, 5])
    assert res["relevance_ranks"] == [1]
    assert res["metrics"]["mrr"] == 1.0
    assert res["metrics"]["recall@1"] == 1.0
    assert res["metrics"]["complete_set@1"] == 1.0
    assert res["metrics"]["ndcg@1"] == 1.0


def test_compute_metrics_multi_chunk_partial():
    # 2 gold chunks, only 1 retrieved in top 1, 2nd retrieved at rank 4
    gold = ["c1", "c4"]
    retrieved = ["c1", "c2", "c3", "c4", "c5"]
    res = compute_metrics_for_question(gold, retrieved, ks=[1, 3, 5])
    assert res["relevance_ranks"] == [1, 4]
    assert res["metrics"]["mrr"] == 1.0
    # At k=1: hits=1, recall=0.5, complete_set=0.0
    assert res["metrics"]["recall@1"] == 0.5
    assert res["metrics"]["complete_set@1"] == 0.0
    # At k=3: still only c1 present
    assert res["metrics"]["recall@3"] == 0.5
    assert res["metrics"]["complete_set@3"] == 0.0
    # At k=5: both present
    assert res["metrics"]["recall@5"] == 1.0
    assert res["metrics"]["complete_set@5"] == 1.0


def test_compute_metrics_unanswerable_empty_gold():
    gold = []
    retrieved = ["c1", "c2", "c3"]
    res = compute_metrics_for_question(gold, retrieved, ks=[1, 3, 5])
    assert res["relevance_ranks"] == []
    assert res["metrics"]["mrr"] is None
    assert res["metrics"]["recall@1"] is None
    assert res["metrics"]["complete_set@1"] is None


def test_aggregate_group_metrics_macro_averaging():
    # Verify unanswerables (mrr is None) are excluded and macro-averaging is exact
    q1 = {
        "metrics": {
            "mrr": 1.0, "recall@1": 1.0, "ndcg@1": 1.0, "complete_set@1": 1.0,
            "recall@3": 1.0, "ndcg@3": 1.0, "complete_set@3": 1.0,
            "recall@5": 1.0, "ndcg@5": 1.0, "complete_set@5": 1.0,
            "recall@10": 1.0, "ndcg@10": 1.0, "complete_set@10": 1.0
        }
    }
    q2 = {
        "metrics": {
            "mrr": 0.5, "recall@1": 0.0, "ndcg@1": 0.0, "complete_set@1": 0.0,
            "recall@3": 0.5, "ndcg@3": 0.5, "complete_set@3": 0.0,
            "recall@5": 1.0, "ndcg@5": 0.8, "complete_set@5": 1.0,
            "recall@10": 1.0, "ndcg@10": 0.8, "complete_set@10": 1.0
        }
    }
    q3_unans = {
        "metrics": {
            "mrr": None, "recall@1": None, "ndcg@1": None, "complete_set@1": None,
            "recall@3": None, "ndcg@3": None, "complete_set@3": None,
            "recall@5": None, "ndcg@5": None, "complete_set@5": None,
            "recall@10": None, "ndcg@10": None, "complete_set@10": None
        }
    }

    agg = aggregate_group_metrics([q1, q2, q3_unans])
    # n = 2 valid questions
    assert agg["mean_mrr"] == 0.75
    assert agg["mean_recall@1"] == 0.5
    assert agg["complete_evidence_set@1"] == 0.5
    assert agg["complete_evidence_set@3"] == 0.5
    assert agg["complete_evidence_set@5"] == 1.0


def test_calc_stats():
    vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    stats = calc_stats(vals)
    assert stats["mean_s"] == 0.3
    assert stats["p50_s"] == 0.3
    assert stats["min_s"] == 0.1
    assert stats["max_s"] == 0.5
    assert stats["mean_ms"] == 300.0


def test_bge_instruction_string():
    assert BGE_INSTRUCTION == "Represent this sentence for searching relevant passages: "

