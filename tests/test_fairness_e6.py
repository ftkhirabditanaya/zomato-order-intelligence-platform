"""Focused tests for Part E Task 6 fairness metrics."""

from __future__ import annotations

import pandas as pd
import numpy as np

from src.fairness import aggregate_fairness, band_policy, per_group_fairness, safe_div


def test_safe_div_zero_denominator():
    assert safe_div(1, 0) is None
    assert safe_div(0, 5) == 0.0


def test_per_group_fairness_and_aggregates():
    df = pd.DataFrame({
        "city": ["A", "A", "A", "A", "B", "B", "B", "B"],
        "y":    [1,   0,   1,   0,   1,   0,   0,   0],
        "p":    [1,   1,   0,   0,   1,   0,   1,   0],
    })
    rows = per_group_fairness(df, group_col="city", y_true_col="y", y_pred_col="p")
    rows = sorted(rows, key=lambda r: r["group"])
    a = rows[0]
    assert a["group"] == "A"
    assert a["n"] == 4
    assert a["positives"] == 2
    assert a["negatives"] == 2
    assert a["predicted_positive"] == 2
    assert a["tp"] == 1 and a["fp"] == 1 and a["fn"] == 1 and a["tn"] == 1
    assert a["selection_rate"] == 0.5
    assert a["true_positive_rate"] == 0.5
    assert a["false_positive_rate"] == 0.5
    assert a["precision"] == 0.5
    b = rows[1]
    assert b["selection_rate"] == 0.5
    assert b["true_positive_rate"] == 1.0
    assert b["false_positive_rate"] == 1/3
    assert b["precision"] == 0.5
    agg = aggregate_fairness(rows)
    assert agg["demographic_parity_difference"] == 0.0
    assert abs(agg["equal_opportunity_difference"] - 0.5) < 1e-9
    assert agg["selection_ratio"] == 1.0
    assert agg["selection_ratio_below_0_80"] is False


def test_aggregate_flags_selection_ratio_below_080():
    rows = [
        {"selection_rate": 0.2, "true_positive_rate": 0.5},
        {"selection_rate": 0.1, "true_positive_rate": 0.4},
    ]
    agg = aggregate_fairness(rows)
    assert abs(agg["selection_ratio"] - 0.5) < 1e-9
    assert agg["selection_ratio_below_0_80"] is True
    assert abs(agg["demographic_parity_difference"] - 0.1) < 1e-9
    assert abs(agg["equal_opportunity_difference"] - 0.1) < 1e-9


def test_band_policy_covers_all_orders_once():
    probas = np.array([0.0, 0.129, 0.13, 0.299, 0.3, 0.9])
    bands = band_policy(probas, low=0.13, high=0.30)
    counts = [b["count_test_set"] for b in bands]
    assert counts == [2, 2, 2]
    assert sum(counts) == len(probas)
    assert abs(sum(b["expected_per_1000_orders"] for b in bands) - 1000.0) < 1e-9
    assert bands[0]["action"] == "No action"
    assert bands[1]["action"] == "Proactive confirmation message"
    assert bands[2]["action"] == "Human support call"


def test_zero_denominator_metrics_return_none():
    df = pd.DataFrame({"city": ["X"], "y": [0], "p": [0]})
    rows = per_group_fairness(df, group_col="city", y_true_col="y", y_pred_col="p")
    r = rows[0]
    assert r["true_positive_rate"] is None  # no positives
    assert r["precision"] is None  # no predicted positives
    assert r["false_positive_rate"] == 0.0
