"""Run Part C Task C4 only: Isolation Forest contamination sensitivity + recommendation.

Reuses verified C3 combined cleaned + numeric-median-imputed population + evaluation;
runs only contamination .005,.01,.02 with random_state42; no C4 changes to C3.
Read-only data; no reports/models/plots/datasets; no C5.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.partC_c3_anomaly import _format_table
from src.customer_intelligence import C4_CONTAMINATION_VALUES, run_c4_isolation_forest_sensitivity

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"


def main() -> None:
    train = pd.read_csv(DATA / "train.csv").reset_index(drop=True); test = pd.read_csv(DATA / "test.csv").reset_index(drop=True); anomaly_truth = pd.read_csv(DATA / "anomaly_truth.csv").reset_index(drop=True)
    train_before = train.copy(deep=True); test_before = test.copy(deep=True); truth_before = anomaly_truth.copy(deep=True)
    result = run_c4_isolation_forest_sensitivity(train, test, anomaly_truth)
    pd.testing.assert_frame_equal(train, train_before); pd.testing.assert_frame_equal(test, test_before); pd.testing.assert_frame_equal(anomaly_truth, truth_before)

    print("Part C C4; only Isolation Forest sensitivity; no C5; no artifacts")
    print("combined population", result["combined_population_size"], "truth positives", result["truth_positive_count"])
    print("same C3 combined cleaned train + test; same combined-population numeric median; no re-preprocessing")
    print("features in order", ",".join(result["X_anomaly_feature_names"]))
    print("contamination_values", C4_CONTAMINATION_VALUES, "random_state=42; all other IsolationForest parameters scikit-learn defaults")
    print("contamination values checked", list(C4_CONTAMINATION_VALUES))
    print("\nONE THREE-ROW C4 TABLE; contamination flagged TP precision recall F1; FP=flagged-TP FN=truth_positive-TP; independently verified")
    print(_format_table(result["sensitivity"], digits=9))
    print("\nC3 + C4 contamination=.01 exact match", result["c3_01_consistency"], result["c3_isolation_forest_01"])
    print("\nRECOMMENDATION; at most120 words")
    print(result["recommendation"])
    print("word_count", result["recommendation_word_count"], "word_limit", result["recommendation_word_limit"])
    print("Part A order_value_inr skewness before_log", result["order_value_inr_skewness_before_log"], "after_log", result["order_value_inr_skewness_after_log"])
    print("masking evidence (observed, not assumed)", result["masking_evidence"])


if __name__ == "__main__":
    main()
