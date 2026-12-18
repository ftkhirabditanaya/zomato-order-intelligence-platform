"""Part E Task 6 fairness/oversight analysis (reproducible).

Run from repository root:
    python scripts/partE_e6_fairness.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.fairness import aggregate_fairness, band_policy, per_group_fairness  # noqa: E402

TEST_CSV = ROOT / "data" / "test.csv"
TRAIN_CSV = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"


def main() -> int:
    test = pd.read_csv(TEST_CSV)
    model = joblib.load(MODEL_PATH)
    threshold_payload = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(threshold_payload["threshold"])

    probas = model.predict_proba(test)[:, 1]
    preds = (probas >= threshold).astype(int)
    eval_df = test.copy()
    eval_df["cancel_probability"] = probas
    eval_df["predicted_cancel"] = preds
    eval_df["actual_cancel"] = eval_df["cancelled"].astype(int)

    rows = per_group_fairness(eval_df, group_col="city", y_true_col="actual_cancel", y_pred_col="predicted_cancel")
    # stable order
    rows = sorted(rows, key=lambda r: r["group"])
    agg = aggregate_fairness(rows)
    bands = band_policy(probas, low=threshold, high=0.30)

    report = {
        "threshold": threshold,
        "threshold_source": "models/cancel_threshold.json (minimum expected cost on training OOF predictions; sweep 0.05..0.95 step 0.01)",
        "test_rows": int(len(test)),
        "test_positive_rate": float(eval_df["actual_cancel"].mean()),
        "per_city": rows,
        "aggregate": agg,
        "oversight_bands": bands,
        "band_derivation": {
            "lower_boundary": threshold,
            "upper_boundary": 0.30,
            "rationale": "Lower boundary is the chosen min-expected-cost threshold from Part B OOF sweep (0.13). Upper boundary 0.30 is a higher-precision sweep point (OOF precision 0.43, recall 0.18) used to reserve costly human support for higher-risk cases; proactive confirmation covers the action band between 0.13 and 0.30."
        }
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
