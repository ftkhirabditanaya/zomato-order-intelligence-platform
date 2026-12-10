"""Run Part C Task C3 only: three-method combined-population anomaly detection.

Reads cleaned `data/train.csv`, `data/test.csv`, `data/anomaly_truth.csv` read-only.
Creates no reports/models/plots/datasets; no C4 sensitivity; no C5; no artifacts.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.partC_c1_segmentation import markdown_table
from src.customer_intelligence import C3_METHOD_NAMES, run_c3_anomaly_detection

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
TRAIN_PATH = DATA / "train.csv"
TEST_PATH = DATA / "test.csv"
ANOMALY_TRUTH_PATH = DATA / "anomaly_truth.csv"


def main() -> None:
    train = pd.read_csv(TRAIN_PATH).reset_index(drop=True); test = pd.read_csv(TEST_PATH).reset_index(drop=True); anomaly_truth = pd.read_csv(ANOMALY_TRUTH_PATH).reset_index(drop=True)
    train_before = train.copy(deep=True); test_before = test.copy(deep=True); truth_before = anomaly_truth.copy(deep=True)
    result = run_c3_anomaly_detection(train, test, anomaly_truth)
    pd.testing.assert_frame_equal(train, train_before); pd.testing.assert_frame_equal(test, test_before); pd.testing.assert_frame_equal(anomaly_truth, truth_before)

    print("Part C C3 anomaly detection; combined cleaned train + test; combined-population numeric median; no C4/C5")
    print("\n1 COMBINED POPULATION SIZE", result["combined_population_size"])
    print("\n2 GROUND-TRUTH POSITIVE COUNT", result["truth_positive_count"])
    print("ground truth source data/anomaly_truth.csv; y_true=order_id.isin(anomaly_truth.order_id); evaluation only")
    print("truth matching", result["truth_id_matching"])

    print("\n3 IMPUTATION DETAILS required numeric features; combined-population median; `median_imputation_value` + missing counts")
    print(_format_table(pd.DataFrame(result["imputation"])))

    print("\n4 Z-SCORE PARAMETERS + CONFIGURATION")
    print("order_value_inr combined imputed; z=(x-mean)/std; population_std_ddof=0; flag=abs(z) > 3; strict_threshold=3")
    print("mean", result["zscore_mean"], "std_ddof=0", result["zscore_std"], "threshold", result["zscore_threshold"])

    print("\n5 IQR PARAMETERS + CONFIGURATION")
    print("order_value_inr combined imputed; Q1 + Q3 pandas interpolation='linear'; IQR=Q3-Q1; lower=Q1-1.5*IQR; upper=Q3+1.5*IQR; flag=x<lower OR x>upper; strict")
    print(result["iqr_params"])

    print("\n6 ISOLATION FOREST CONFIGURATION")
    print(result["isolation_forest_config"])
    print("features in order", ",".join(result["X_anomaly_feature_names"]))
    print("contamination=0.01 random_state=42; all other parameters scikit-learn defaults; fit + predict combined imputed; raw -1 anomaly raw +1 inlier; raw -1 converted to bool true")

    print("\n7 ONE THREE-METHOD COMPARISON TABLE")
    print(_format_table(result["comparison"], digits=9))
    print("methods", C3_METHOD_NAMES, "metrics flagged TP precision recall F1; FP=flagged-TP FN=truth_positive-TP; zero denominators=0; verified sklearn + hand")
    print("C3 ONLY; no C4/C5; no artifacts")


def _format_table(df: pd.DataFrame, *, digits: int = 6) -> str:
    """Reuse tested C1 Markdown renderer; Python scalar conversion; no optional `tabulate`."""
    import numpy as np

    rows: list[list[object]] = []
    for raw_row in df.to_dict("records"):
        row: list[object] = []
        for value in raw_row.values():
            if isinstance(value, np.generic):
                value = value.item()
            row.append(value)
        rows.append(row)
    return markdown_table(df.columns.tolist(), rows, digits=digits)


if __name__ == "__main__":
    main()
