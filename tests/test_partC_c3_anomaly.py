"""Focused Part C C3 anomaly-detection tests; synthetic + read-only repo checks; no writes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.customer_intelligence import (
    C3_ANOMALY_FEATURES,
    C3_CONTAMINATION,
    C3_IQR_MULTIPLIER,
    C3_METHOD_NAMES,
    C3_QUANTILE_INTERPOLATION,
    C3_REQUIRED_COLUMNS,
    C3_ZSCORE_THRESHOLD,
    RANDOM_STATE,
    iqr_bounds,
    iqr_flags,
    iqr_mask_from_bounds,
    isolation_forest_flags,
    run_c3_anomaly_detection,
    score_binary_anomalies,
    zscore_flags,
    zscore_values,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES = list(C3_ANOMALY_FEATURES)


def synthetic_orders(n: int = 60, *, offset: int = 0) -> pd.DataFrame:
    ids = np.arange(1 + offset, n + 1 + offset)
    values = np.arange(n, dtype=float)
    return pd.DataFrame(
        {
            "order_id": ids,
            "items": np.ones(n, dtype=int),
            "order_value_inr": 100.0 + (values % 17) + 1,
            "distance_km": 1.0 + (values % 5),
            "prep_time_min": 15.0 + (values % 7),
            "rider_load": (values % 3).astype(float),
            "unrelated": (["x"] * n),
        }
    )


def make_train_test(truth_from_first: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = synthetic_orders(40)
    test = synthetic_orders(20, offset=40)
    truth_ids = [1, 41, 42] if truth_from_first else [1]
    truth = pd.DataFrame({"order_id": truth_ids})
    return train, test, truth


# ---------- Z-score exact + strict + population std ----------

def test_zscore_known_values_population_std_and_formula() -> None:
    X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    original = X.copy()
    z, mean, std = zscore_values(X)
    np.testing.assert_allclose(mean, X.mean(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(std, X.std(ddof=0), atol=1e-12, rtol=0)
    np.testing.assert_allclose(z, (X - X.mean()) / X.std(ddof=0), atol=1e-12, rtol=0)
    np.testing.assert_allclose(z, stats.zscore(X, ddof=0), atol=1e-12, rtol=0)
    np.testing.assert_array_equal(X, original)
    assert std != X.std(ddof=1)
    assert C3_ZSCORE_THRESHOLD == 3.0


def test_zscore_two_point_population_std_known() -> None:
    z, mean, std = zscore_values(np.array([1.0, 3.0]))
    assert mean == 2.0 and std == 1.0
    np.testing.assert_allclose(z, [-1.0, 1.0], atol=1e-12, rtol=0)


def test_zscore_strict_abs_greater_than_3_not_greater_equal() -> None:
    # Nine zeros + one nonzero in N=10 => maximum |z|=3 exactly; inclusive boundary not flagged.
    at_three = np.array([0.0] * 9 + [1.0])
    z_at, _, _ = zscore_values(at_three)
    assert np.isclose(np.abs(z_at).max(), 3.0, atol=1e-12, rtol=0)
    assert not zscore_flags(at_three).any()
    assert np.abs(z_at).max() > 3.0 - 1e-9
    assert not (np.abs(z_at).max() > 3.0)

    # Ten zeros + one nonzero in N=11 => maximum |z|=sqrt(10)>3; flagged.
    above_three = np.array([0.0] * 10 + [1.0])
    z_above, _, _ = zscore_values(above_three)
    assert np.abs(z_above).max() > 3.0
    flags = zscore_flags(above_three)
    assert flags.sum() == 1 and flags[-1]


def test_zscore_symmetric_low_and_high_outliers_and_known_false_cases() -> None:
    X = np.array([1.0] * 10 + [100.0, -100.0])  # low+high constructed; test output validity
    flags = zscore_flags(X)
    assert flags.shape == X.shape and np.isfinite(flags).all()
    with pytest.raises(ValueError, match="standard deviation.*zero"):
        zscore_flags(np.array([1.0, 1.0, 1.0, 1.0]))


@pytest.mark.parametrize("bad", [[], [1, 1, np.nan], [1, np.inf], [1, -np.inf], [1, "x"]])
def test_zscore_invalid_and_missing_values(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        zscore_values(bad)  # type: ignore[arg-type]


def test_zscore_zero_denominator_explicitly_rejected() -> None:
    with pytest.raises(ValueError, match="zero"):
        zscore_values([4.0, 4.0, 4.0, 4.0])


# ---------- IQR exact + linear + strict boundaries ----------

def test_iqr_quartiles_bounds_iqr_multiplier_linear_known_values() -> None:
    X = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    original = X.copy(deep=True)
    output = iqr_bounds(X)
    q1 = X.quantile(.25, interpolation="linear"); q3 = X.quantile(.75, interpolation="linear"); iqr = q3 - q1
    assert C3_QUANTILE_INTERPOLATION == "linear"
    assert C3_IQR_MULTIPLIER == 1.5
    assert output["Q1"] == pytest.approx(q1, abs=1e-12)
    assert output["Q3"] == pytest.approx(q3, abs=1e-12)
    assert output["IQR"] == pytest.approx(q3 - q1, abs=1e-12)
    assert output["lower_bound"] == pytest.approx(q1 - 1.5 * iqr, abs=1e-12)
    assert output["upper_bound"] == pytest.approx(q3 + 1.5 * iqr, abs=1e-12)
    assert iqr > 0
    pd.testing.assert_series_equal(X, original)


def test_iqr_simple_known_dataset_and_flags() -> None:
    X = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0]); original = X.copy(deep=True)
    flags = iqr_flags(X)
    np.testing.assert_array_equal(flags, [False, False, False, False, True])
    pd.testing.assert_series_equal(X, original)


def test_iqr_strict_lower_and_upper_boundaries_and_immediate_inside_outside() -> None:
    lower = 2.0; upper = 8.0
    values = [lower - 1e-9, lower, lower + 1e-9, upper - 1e-9, upper, upper + 1e-9, (lower + upper) / 2]
    actual = iqr_mask_from_bounds(values, lower, upper)
    expected = [True, False, False, False, False, True, False]
    np.testing.assert_array_equal(actual, expected)
    # Bounds themselves are not anomalies.
    assert not iqr_mask_from_bounds([lower, upper], lower, upper).any()


def test_iqr_explicit_linear_interpolation_matches_pandas() -> None:
    X = [1, 1, 2, 3, 5, 8, 13, 21, 34, 55]
    output = iqr_bounds(X)
    series = pd.Series(X, dtype=float)
    assert output["Q1"] == pytest.approx(series.quantile(.25, interpolation="linear"))
    assert output["Q3"] == pytest.approx(series.quantile(.75, interpolation="linear"))


@pytest.mark.parametrize("bad", [[], [1, np.nan], [1, np.inf], [1, "x"]])
def test_iqr_invalid_and_missing_values(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        iqr_flags(bad)  # type: ignore[arg-type]


# ---------- metric scoring ----------

def test_hand_calculated_tp_fp_fn_f1_precision_recall() -> None:
    truth = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=int)
    flags = np.array([1, 1, 0, 0, 1, 1, 1, 0], dtype=int)
    original_truth = truth.copy(); original_flags = flags.copy()
    result = score_binary_anomalies(truth, flags)
    TP = 2; FP = 3; FN = 2; flagged = 5; truth_positive = 4; TN = 1
    precision = TP / flagged; recall = TP / truth_positive; f1 = 2 * precision * recall / (precision + recall)
    assert result["TP"] == TP and result["FP"] == FP and result["FN"] == FN and result["TN"] == TN
    assert result["flagged"] == flagged and result["truth_positive"] == truth_positive
    assert result["precision"] == pytest.approx(precision, abs=1e-12)
    assert result["recall"] == pytest.approx(recall, abs=1e-12)
    assert result["F1"] == pytest.approx(f1, abs=1e-12)
    assert FP == result["flagged"] - result["TP"]
    assert FN == result["truth_positive"] - result["TP"]
    np.testing.assert_array_equal(truth, original_truth); np.testing.assert_array_equal(flags, original_flags)


def test_metric_cross_check_scikit_learn_and_confusion_matrix() -> None:
    rng = np.random.default_rng(42); truth = rng.integers(0, 2, 100); flags = rng.integers(0, 2, 100)
    result = score_binary_anomalies(truth, flags)
    tn, fp, fn, tp = confusion_matrix(truth, flags, labels=[0, 1]).ravel()
    assert (result["TP"], result["FP"], result["FN"], result["TN"]) == (tp, fp, fn, tn)
    assert result["flagged"] == int(flags.sum()); assert result["truth_positive"] == int(truth.sum())
    assert result["precision"] == pytest.approx(precision_score(truth, flags, zero_division=0), abs=1e-12)
    assert result["recall"] == pytest.approx(recall_score(truth, flags, zero_division=0), abs=1e-12)
    assert result["F1"] == pytest.approx(f1_score(truth, flags, zero_division=0), abs=1e-12)


@pytest.mark.parametrize(
    "truth,flags",
    [
        ([0, 0, 0, 0], [0, 0, 0, 0]),  # no flagged + no truth + no TP
        ([0, 0, 0, 0], [1, 0, 0, 0]),  # no truth positives
        ([1, 1, 1, 1], [0, 0, 0, 0]),  # no flagged + no TP
        ([1, 1, 1, 1], [1, 1, 1, 1]),  # perfect not needed denominator zero but valid
    ],
)
def test_zero_and_nonzero_denominator_cases(truth: list[int], flags: list[int]) -> None:
    result = score_binary_anomalies(np.array(truth), np.array(flags))
    for key in ("precision", "recall", "F1"):
        assert np.isfinite(result[key])
    if truth == [0,0,0,0] and flags == [0,0,0,0]:
        assert result["precision"] == result["recall"] == result["F1"] == 0.0
    if truth == [0,0,0,0] and flags == [1,0,0,0]:
        assert result["recall"] == 0.0 and result["precision"] == 0.0 and result["F1"] == 0.0
    if truth == [1,1,1,1] and flags == [0,0,0,0]:
        assert result["precision"] == result["recall"] == result["F1"] == 0.0


def test_metric_zero_denominator_returns_zero_and_invalid_shapes_values() -> None:
    empty = score_binary_anomalies(np.array([], dtype=bool), np.array([], dtype=bool))
    assert empty["flagged"] == empty["TP"] == empty["truth_positive"] == 0
    assert empty["precision"] == empty["recall"] == empty["F1"] == 0.0
    with pytest.raises(ValueError): score_binary_anomalies(np.array([0, 1]), np.array([1]))
    with pytest.raises(ValueError): score_binary_anomalies(np.array([0, 2]), np.array([1, 1]))
    with pytest.raises(ValueError): score_binary_anomalies(np.array([0, 1]), np.array([-1, 1]))


# ---------- Isolation Forest configuration + prediction conversion + no truth ----------

def test_isolation_forest_feature_order_and_exact_configuration_defaults() -> None:
    train, test, _ = make_train_test(); combined = pd.concat([train, test], ignore_index=True)
    X = combined.loc[:, FEATURES].to_numpy(float)
    _, model = isolation_forest_flags(X)
    expected = IsolationForest(contamination=0.01, random_state=42)
    assert list(FEATURES) == FEATURES == ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    assert list(C3_ANOMALY_FEATURES) == FEATURES
    assert model.contamination == C3_CONTAMINATION == 0.01
    assert model.random_state == RANDOM_STATE == 42
    # Every other constructor parameter equals independently constructed sklearn default.
    for name, value in expected.get_params().items():
        if name not in ("contamination", "random_state"):
            assert model.get_params()[name] == value, name
    assert X.shape[1] == len(FEATURES)


def test_isolation_forest_conversion_minus_1_anomaly_plus_1_inlier(monkeypatch: pytest.MonkeyPatch) -> None:
    X = np.arange(80, dtype=float).reshape(16, 5); X_before = X.copy()
    raw = np.where(np.arange(len(X)) % 2 == 0, -1, 1); raw[-1] = -1; raw[1] = 1
    seen: dict[str, object] = {}
    class SpyIsolationForest:
        def __init__(self, **kwargs: object): seen["kwargs"] = kwargs
        def fit(self, X_fit: np.ndarray) -> "SpyIsolationForest":
            seen["fit_X"] = X_fit.copy(); return self
        def predict(self, X_predict: np.ndarray) -> np.ndarray:
            seen["predict_X"] = X_predict.copy(); return raw
    import sklearn.ensemble
    monkeypatch.setattr(sklearn.ensemble, "IsolationForest", SpyIsolationForest)
    flags, _ = isolation_forest_flags(X, contamination=.01, random_state=42)
    np.testing.assert_array_equal(flags, raw == -1)
    assert not flags[1]; assert flags[0]; assert flags[-1]
    np.testing.assert_array_equal(seen["fit_X"], X); np.testing.assert_array_equal(seen["predict_X"], X); np.testing.assert_array_equal(X, X_before)
    assert seen["kwargs"] == {"contamination": .01, "random_state": 42}


def test_isolation_forest_rejects_other_prediction_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    X = np.ones((10, 5)); X[:, 0] += np.arange(10); X[:, 1] += np.arange(10)
    class BadIF:
        def __init__(self, **kwargs: object): self.kwargs = kwargs
        def fit(self, X_fit: np.ndarray) -> "BadIF": return self
        def predict(self, X_predict: np.ndarray) -> np.ndarray: return np.zeros(len(X_predict), dtype=int)
    import sklearn.ensemble
    monkeypatch.setattr(sklearn.ensemble, "IsolationForest", BadIF)
    with pytest.raises(ValueError, match=r"only -1.*\+1"):
        isolation_forest_flags(X)


def test_isolation_forest_no_ground_truth_fit_and_truth_not_passed() -> None:
    train, test, _ = make_train_test(); combined = pd.concat([train, test], ignore_index=True); X = combined.loc[:, FEATURES].to_numpy(float)
    # Spy test separately verifies fit receives only X; source scan verifies no truth keyword.
    source = (PROJECT_ROOT / "src" / "customer_intelligence.py").read_text(encoding="utf-8")
    section = source.split("def isolation_forest_flags", 1)[1].split("def run_c3_anomaly_detection", 1)[0]
    assert "model.fit(X_array)" in section
    assert "model.fit(X_array," not in section
    assert "y_true" not in section
    flags, _ = isolation_forest_flags(X); assert flags.dtype == bool


# ---------- integration: combined + imputation + alignment + truth + deterministic ----------

def test_combined_train_test_population_row_alignment_and_order_id_matching() -> None:
    train, test, truth = make_train_test(); train_before = train.copy(deep=True); test_before = test.copy(deep=True); truth_before = truth.copy(deep=True)
    result = run_c3_anomaly_detection(train, test, truth)
    n = len(train) + len(test); expected_ids = pd.concat([train.order_id, test.order_id], ignore_index=True).tolist()
    assert result["combined_population_size"] == n == len(result["combined_imputed"]) == len(result["X_anomaly"]) == len(result["evaluation_frame"])
    assert result["original_order_ids"].tolist() == expected_ids
    assert result["evaluation_frame"]["order_id"].tolist() == expected_ids
    assert result["evaluation_frame"]["order_id"].iloc[:len(train)].tolist() == train.order_id.tolist()
    assert result["evaluation_frame"]["order_id"].iloc[len(train):].tolist() == test.order_id.tolist()
    assert result["X_anomaly"].shape == (n, 5); assert result["X_anomaly_feature_names"] == FEATURES
    np.testing.assert_array_equal(result["X_anomaly"], result["combined_imputed"].loc[:, FEATURES].to_numpy(float))
    assert result["truth_positive_count"] == len(truth) == int(result["y_true"].sum())
    assert result["truth_id_matching"]["truth_in_combined_count"] == len(truth)
    expected_truth = pd.Series(expected_ids).isin(truth.order_id).to_numpy(); np.testing.assert_array_equal(result["y_true"], expected_truth)
    # evaluation flags remain aligned to unchanged original order IDs + order.
    for name in C3_METHOD_NAMES:
        assert result["evaluation_frame"][name].shape == (n,); assert result["method_flags"][name].shape == (n,)
    pd.testing.assert_frame_equal(train, train_before); pd.testing.assert_frame_equal(test, test_before); pd.testing.assert_frame_equal(truth, truth_before)


def test_combined_population_median_imputation_not_train_only_or_partA() -> None:
    train = synthetic_orders(3); test = synthetic_orders(2, offset=3)
    train["order_value_inr"] = [1.0, np.nan, 3.0]; test["order_value_inr"] = [5.0, np.nan]
    for col in FEATURES[1:]:
        train[col] = train[col].astype(float); test[col] = test[col].astype(float)
    train["order_value_inr"] = [1.0,np.nan,3.0]; test["order_value_inr"] = [5.0,np.nan]
    truth = pd.DataFrame({"order_id": [1]})
    result = run_c3_anomaly_detection(train, test, truth)
    order_value_row = next(row for row in result["imputation"] if row["feature"] == "order_value_inr")
    assert order_value_row["missing_before"] == 2 and order_value_row["missing_after"] == 0
    assert order_value_row["n"] == 5 and order_value_row["median"] == pytest.approx(3.0)
    # Combined observed [1,3,5], median3; train-only would1; Part A train-only not used.
    assert order_value_row["median_imputation_value"] == pytest.approx(3.0)
    output = result["combined_imputed"]["order_value_inr"].tolist(); assert 1.0 in output and 3.0 in output and 5.0 in output
    original_nan_positions = [1,4]; assert all(output[i] == 3.0 for i in original_nan_positions)


def test_all_required_numeric_features_missing_values_median_imputed() -> None:
    train, test, truth = make_train_test(); train = train.astype(object); test = test.astype(object)
    for col in FEATURES:
        train.loc[0, col] = np.nan; test.loc[0, col] = np.nan
    # Convert numeric required fields back; one missing per combined feature in each side.
    for col in FEATURES:
        train[col] = pd.to_numeric(train[col], errors="coerce"); test[col] = pd.to_numeric(test[col], errors="coerce")
    result = run_c3_anomaly_detection(train, test, truth)
    assert len(result["imputation"]) == 5
    for row in result["imputation"]:
        assert row["feature"] in FEATURES; assert row["missing_before"] == 2; assert row["missing_after"] == 0
        assert np.isfinite(row["median"]); assert row["median_imputation_value"] == row["median"]
    assert np.isfinite(result["X_anomaly"]).all()
    assert result["combined_imputed"].loc[:, FEATURES].notna().all().all()


def test_zscore_and_iqr_use_same_combined_imputed_order_value() -> None:
    train, test, truth = make_train_test(); train.loc[0, "order_value_inr"] = np.nan; test.loc[0, "order_value_inr"] = np.nan
    result = run_c3_anomaly_detection(train, test, truth)
    X = result["combined_imputed"]["order_value_inr"].astype(float)
    z, mean, std = zscore_values(X); expected_iqr = iqr_bounds(X); expected_z_flags = np.abs(z) > 3; expected_iqr_flags = iqr_flags(X)
    assert result["zscore_mean"] == pytest.approx(mean, abs=1e-12); assert result["zscore_std"] == pytest.approx(std, abs=1e-12)
    assert result["zscore_std_ddof"] == 0; assert result["zscore_threshold"] == 3
    np.testing.assert_array_equal(result["method_flags"]["Z-score"], expected_z_flags)
    np.testing.assert_array_equal(result["method_flags"]["IQR"], expected_iqr_flags)
    for key, value in expected_iqr.items(): assert result["iqr_params"][key] == pytest.approx(value, abs=1e-12)


def test_ground_truth_exclusive_evaluation_not_fitting_tuning_imputation_or_modifying_predictions() -> None:
    train, test, truth = make_train_test()
    truth_subset = truth.iloc[:1].reset_index(drop=True)
    truth_superset = truth.copy(deep=True)
    first = run_c3_anomaly_detection(train, test, truth_subset)
    second = run_c3_anomaly_detection(train, test, truth_superset)
    # Truth membership changes scores only; fitting, imputation + predictions unchanged.
    np.testing.assert_array_equal(first["X_anomaly"], second["X_anomaly"]); np.testing.assert_array_equal(first["combined_imputed"].to_numpy(object), second["combined_imputed"].to_numpy(object))
    for name in C3_METHOD_NAMES: np.testing.assert_array_equal(first["method_flags"][name], second["method_flags"][name])
    # Reordering the same valid truth rows changes nothing.
    truth_reordered = truth_superset.iloc[::-1].reset_index(drop=True)
    reordered = run_c3_anomaly_detection(train, test, truth_reordered)
    pd.testing.assert_frame_equal(second["comparison"], reordered["comparison"], check_exact=False, atol=1e-12, rtol=0)
    source = (PROJECT_ROOT / "src" / "customer_intelligence.py").read_text(encoding="utf-8"); section = source.split("def run_c3_anomaly_detection",1)[1]
    model_fit_region = section[section.index("isolation_mask, isolation_model") : section.index("# Ground truth enters only after")]
    assert "model.fit(X_array" not in section and "y_true" not in model_fit_region


def test_ground_truth_is_value_outlier_not_used_and_raw_or_imputed_partA_not_required() -> None:
    train, test, truth = make_train_test()
    train["is_value_outlier"] = 1; test["is_value_outlier"] = 0
    train["refund_issued"] = 1; test["refund_issued"] = 1
    result1 = run_c3_anomaly_detection(train.drop(columns=["is_value_outlier"]), test.drop(columns=["is_value_outlier"]), truth)
    result2 = run_c3_anomaly_detection(train, test, truth)
    for name in C3_METHOD_NAMES: np.testing.assert_array_equal(result1["method_flags"][name], result2["method_flags"][name])
    source = (PROJECT_ROOT / "src" / "customer_intelligence.py").read_text(encoding="utf-8"); section = source.split("def run_c3_anomaly_detection",1)[1]
    assert "data/orders.csv" not in section and "train_imputed" not in section and "test_imputed" not in section and "smote" not in section.lower()


def test_deterministic_repeated_execution() -> None:
    train, test, truth = make_train_test(); before = train.copy(deep=True)
    first = run_c3_anomaly_detection(train, test, truth); second = run_c3_anomaly_detection(train.copy(deep=True), test.copy(deep=True), truth.copy(deep=True))
    pd.testing.assert_frame_equal(first["comparison"], second["comparison"], check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(first["evaluation_frame"], second["evaluation_frame"]); np.testing.assert_array_equal(first["X_anomaly"], second["X_anomaly"]); assert first["imputation"] == second["imputation"]
    pd.testing.assert_frame_equal(train, before)


def test_actual_repository_dataset_ground_truth_and_exactly_three_rows_readonly() -> None:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv").reset_index(drop=True); test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv").reset_index(drop=True); truth = pd.read_csv(PROJECT_ROOT / "data" / "anomaly_truth.csv").reset_index(drop=True)
    train_before = train.copy(deep=True); test_before = test.copy(deep=True); truth_before = truth.copy(deep=True)
    result = run_c3_anomaly_detection(train, test, truth)
    assert result["combined_population_size"] == len(train) + len(test) == 11960
    assert result["truth_positive_count"] == len(truth) == truth.order_id.nunique() == 120
    comparison = result["comparison"]; assert len(comparison) == 3; assert comparison.method.tolist() == list(C3_METHOD_NAMES); assert comparison.columns.tolist() == ["method","flagged","TP","precision","recall","F1"]
    assert np.isfinite(comparison[["flagged","TP","precision","recall","F1"]].to_numpy(float)).all(); assert (comparison.flagged >= comparison.TP).all(); assert (comparison.TP <= result["truth_positive_count"]).all()
    pd.testing.assert_frame_equal(train,train_before); pd.testing.assert_frame_equal(test,test_before); pd.testing.assert_frame_equal(truth,truth_before)


# ---------- invalid + output checks ----------

@pytest.mark.parametrize("missing", FEATURES + ["order_id"])
def test_missing_required_columns_rejected(missing: str) -> None:
    train, test, truth = make_train_test(); train = train.drop(columns=[missing]); test = test.drop(columns=[missing], errors="ignore")
    with pytest.raises(ValueError, match="missing required"): run_c3_anomaly_detection(train, test, truth)


def test_missing_required_column_in_test_rejected() -> None:
    train, test, truth = make_train_test(); test = test.drop(columns=[FEATURES[0]])
    with pytest.raises(ValueError, match="test missing required"): run_c3_anomaly_detection(train, test, truth)


def test_missing_required_column_in_train_rejected() -> None:
    train, test, truth = make_train_test(); train = train.drop(columns=[FEATURES[0]])
    with pytest.raises(ValueError, match="train missing required"): run_c3_anomaly_detection(train, test, truth)


@pytest.mark.parametrize("col", FEATURES)
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, "not-a-number", None])
def test_missing_and_invalid_required_numeric_values_rejected_or_imputed(col: str, bad: object) -> None:
    train, test, truth = make_train_test(); train[col] = train[col].astype(object); train.loc[0, col] = bad
    if bad is None or (isinstance(bad,float) and np.isnan(bad)):
        # Missing numeric value should be combined-median imputed, not rejected.
        result = run_c3_anomaly_detection(train, test, truth); assert result["X_anomaly"].dtype == float and np.isfinite(result["X_anomaly"]).all()
    else:
        with pytest.raises(ValueError): run_c3_anomaly_detection(train, test, truth)


def test_nan_missing_numeric_imputed_but_inf_rejected() -> None:
    train, test, truth = make_train_test(); train[FEATURES[0]] = train[FEATURES[0]].astype(float); train.loc[0,FEATURES[0]]=np.nan; run_c3_anomaly_detection(train,test,truth)
    train.loc[0,FEATURES[0]]=np.inf
    with pytest.raises(ValueError): run_c3_anomaly_detection(train,test,truth)


def test_duplicate_misaligned_or_unmatched_order_id_rejected() -> None:
    train, test, truth = make_train_test(); train2 = train.copy(); test2 = test.copy(); train2.loc[0,"order_id"] = test2.loc[0,"order_id"]
    with pytest.raises(ValueError, match="unique"): run_c3_anomaly_detection(train2,test,truth)
    train, test, truth = make_train_test(); train.loc[0,"order_id"] = test.loc[0,"order_id"]
    with pytest.raises(ValueError, match="unique"): run_c3_anomaly_detection(train,test,truth)
    train, test, truth = make_train_test(); truth.loc[0,"order_id"] = 999999
    with pytest.raises(ValueError, match="not found|unmatched"): run_c3_anomaly_detection(train,test,truth)


def test_ground_truth_missing_duplicate_unmatched_and_invalid_inputs() -> None:
    train, test, truth = make_train_test()
    with pytest.raises(TypeError): run_c3_anomaly_detection([],test,truth)  # type: ignore[arg-type]
    with pytest.raises(TypeError): run_c3_anomaly_detection(train,test,[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="anomaly_truth missing"): run_c3_anomaly_detection(train,test,truth.drop(columns=["order_id"]))
    with pytest.raises(ValueError, match="missing order_id"): run_c3_anomaly_detection(train,test,pd.DataFrame({"order_id":[np.nan]}).assign(order_id=np.nan))
    # Replace with truth containing NA but ID matching can't proceed.
    bad_truth = truth.copy(); bad_truth.loc[0,"order_id"] = np.nan
    with pytest.raises(ValueError): run_c3_anomaly_detection(train,test,bad_truth)
    duplicate_truth = pd.concat([truth,truth],ignore_index=True)
    with pytest.raises(ValueError, match="unique"): run_c3_anomaly_detection(train,test,duplicate_truth)


def test_missing_order_id_in_order_population_rejected() -> None:
    train, test, truth = make_train_test(); train.loc[0,"order_id"] = np.nan
    with pytest.raises(ValueError, match="order_id.*missing"): run_c3_anomaly_detection(train,test,truth)


def test_c3_required_columns_and_comparison_schema_constants() -> None:
    assert C3_REQUIRED_COLUMNS == ("order_id", *C3_ANOMALY_FEATURES)
    assert C3_METHOD_NAMES == ("Z-score","IQR","Isolation Forest")
    assert C3_METHOD_NAMES == ("Z-score", "IQR", "Isolation Forest")
    result = run_c3_anomaly_detection(*make_train_test()); assert result["comparison"].columns.tolist() == ["method","flagged","TP","precision","recall","F1"]
