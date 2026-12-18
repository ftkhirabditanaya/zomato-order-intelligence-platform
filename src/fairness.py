"""Reusable fairness metrics for Part E Task 6 (cancellation risk)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


def safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return float(num / den)


def per_group_fairness(df: pd.DataFrame, *, group_col: str, y_true_col: str, y_pred_col: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for group, g in df.groupby(group_col):
        y = g[y_true_col].astype(int).to_numpy()
        p = g[y_pred_col].astype(int).to_numpy()
        n = int(len(g))
        positives = int((y == 1).sum())
        negatives = int((y == 0).sum())
        predicted_positive = int((p == 1).sum())
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        tn = int(((p == 0) & (y == 0)).sum())
        rows.append({
            "group": str(group),
            "n": n,
            "positives": positives,
            "negatives": negatives,
            "predicted_positive": predicted_positive,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "selection_rate": safe_div(predicted_positive, n),
            "true_positive_rate": safe_div(tp, positives),
            "false_positive_rate": safe_div(fp, negatives),
            "precision": safe_div(tp, predicted_positive),
        })
    return rows


def aggregate_fairness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sel = [r["selection_rate"] for r in rows if r["selection_rate"] is not None]
    tpr = [r["true_positive_rate"] for r in rows if r["true_positive_rate"] is not None]
    out: dict[str, Any] = {
        "demographic_parity_difference": (max(sel) - min(sel)) if sel else None,
        "equal_opportunity_difference": (max(tpr) - min(tpr)) if tpr else None,
        "selection_ratio": (min(sel) / max(sel)) if sel and max(sel) > 0 else None,
    }
    out["selection_ratio_below_0_80"] = bool(out["selection_ratio"] is not None and out["selection_ratio"] < 0.80)
    return out


def band_policy(probas: np.ndarray, *, low: float = 0.13, high: float = 0.30) -> list[dict[str, Any]]:
    probas = np.asarray(probas, dtype=float)
    n = len(probas)
    bands = [
        {"band": "no_action", "rule": f"p < {low}", "action": "No action", "low": 0.0, "high": low, "inclusive_high": False},
        {"band": "proactive_confirmation", "rule": f"{low} <= p < {high}", "action": "Proactive confirmation message", "low": low, "high": high, "inclusive_high": False},
        {"band": "human_support_call", "rule": f"p >= {high}", "action": "Human support call", "low": high, "high": 1.01, "inclusive_high": True},
    ]
    out = []
    for b in bands:
        if b["band"] == "human_support_call":
            mask = (probas >= b["low"]) & (probas <= 1.0)
        else:
            mask = (probas >= b["low"]) & (probas < b["high"])
        count = int(mask.sum())
        out.append({
            "band": b["band"],
            "probability_rule": b["rule"],
            "action": b["action"],
            "count_test_set": count,
            "share_test_set": float(count / n) if n else None,
            "expected_per_1000_orders": float(count / n * 1000) if n else None,
        })
    return out
