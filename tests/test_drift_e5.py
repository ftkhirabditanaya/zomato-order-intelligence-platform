"""Focused tests for Part E Task 5 drift detection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mlops.drift import (
    SEED,
    classify_psi,
    compute_drift_report,
    ks_numeric,
    make_shifted_test,
    psi_categorical,
    psi_numeric,
)


def test_psi_formula_hand_computable():
    # Reference: 50 in bin A, 50 in bin B. Actual: 25 in bin A, 75 in bin B.
    ref = pd.Series([0] * 50 + [10] * 50)
    act = pd.Series([0] * 25 + [10] * 75)
    out = psi_numeric(ref, act, n_bins=2)
    # edges from quantiles will be [0,10] giving one bin? for binary values duplicates collapse.
    # Use explicit 3-edge case via direct values spanning range.
    ref2 = pd.Series([1, 1, 1, 1, 2, 2, 2, 2])
    act2 = pd.Series([1, 1, 2, 2, 2, 2, 2, 2])
    out2 = psi_numeric(ref2, act2, n_bins=2)
    # expected [0.5,0.5], actual [0.25,0.75]
    psi = (0.25 - 0.5) * np.log(0.25 / 0.5) + (0.75 - 0.5) * np.log(0.75 / 0.5)
    assert abs(out2["psi"] - psi) < 1e-9
    assert out2["actual_bin_count"] == 2


def test_ks_output_and_missing_values_ignored():
    ref = pd.Series([1.0, 2.0, np.nan, 3.0, 4.0])
    act = pd.Series([1.0, 2.0, 3.0, np.nan, 100.0])
    out = ks_numeric(ref, act)
    assert out["reference_n"] == 4
    assert out["actual_n"] == 4
    assert 0.0 <= out["ks_statistic"] <= 1.0
    assert 0.0 <= out["ks_pvalue"] <= 1.0


def test_duplicate_quantile_edges_and_promo_used_single_bin_zero_psi():
    # constant feature collapses to single bin -> PSI 0 by definition
    ref = pd.Series([1] * 100)
    act = pd.Series([1] * 100)
    out = psi_numeric(ref, act, n_bins=10)
    assert out["actual_bin_count"] == 1
    assert out["psi"] == 0.0
    # real promo_used is binary but skewed; quantiles collapse to one bin in this dataset
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    promo = psi_numeric(train["promo_used"], test["promo_used"], n_bins=10)
    assert promo["actual_bin_count"] == 1
    assert promo["psi"] == 0.0
    # few distinct values -> duplicate edges dropped
    ref2 = pd.Series([0,1,2,3,4] * 20)
    act2 = pd.Series([0,1,2,3,4] * 20)
    out2 = psi_numeric(ref2, act2, n_bins=10)
    assert out2["actual_bin_count"] < 10


def test_weather_missing_category_handling():
    ref = pd.Series(["clear", "rain", "heavy_rain", None, np.nan, "clear"])
    act = pd.Series(["clear", "heavy_rain", "heavy_rain", None, "rain", "missing"])
    out = psi_categorical(ref, act, ["clear", "rain", "heavy_rain", "missing"])
    assert out["reference_counts"]["missing"] == 2
    assert out["actual_counts"]["missing"] == 2  # None + "missing"
    assert abs(sum(out["expected_shares"].values()) - 1.0) < 1e-9
    assert abs(sum(out["actual_shares"].values()) - 1.0) < 1e-9


def test_shifted_distance_and_weather_deterministic_and_exact_target():
    test = pd.DataFrame({
        "distance_km": [1.0, 2.0, np.nan, 5.0],
        "weather": ["clear", "rain", "heavy_rain", None],
        "other": [10, 20, 30, 40],
    })
    shifted1, info1 = make_shifted_test(test, seed=SEED)
    shifted2, info2 = make_shifted_test(test, seed=SEED)
    # original unchanged
    assert test["distance_km"].tolist()[0] == 1.0
    assert pd.isna(test.loc[2, "distance_km"])
    # distance shifted by +4 for non-missing only
    assert shifted1.loc[0, "distance_km"] == 5.0
    assert shifted1.loc[1, "distance_km"] == 6.0
    assert pd.isna(shifted1.loc[2, "distance_km"])
    assert shifted1.loc[3, "distance_km"] == 9.0
    # original unchanged
    assert pd.isna(test.loc[2, "distance_km"])
    # deterministic
    assert shifted1["weather"].tolist() == shifted2["weather"].tolist()
    assert info1 == info2
    # exact 25% target rounded
    assert info1["rows"] == 4
    assert info1["target_heavy_rain_count"] == 1  # round(0.25*4)=1
    assert info1["original_heavy_rain_count"] == 1
    assert info1["rows_to_relabel"] == 0
    assert info1["final_heavy_rain_count"] == 1


def test_shifted_weather_relabels_other_categories_including_missing():
    test = pd.DataFrame({
        "distance_km": [1.0] * 10,
        "weather": ["clear"] * 4 + ["rain"] * 3 + ["heavy_rain"] * 1 + [None] * 2,
    })
    shifted, info = make_shifted_test(test, seed=42)
    assert info["original_heavy_rain_count"] == 1
    assert info["target_heavy_rain_count"] == 2  # round(0.25*10)=2 or 3 depending
    # round(2.5)=2 in Python bankers? actually round(2.5)=2, but 0.25*10=2.5; better compute.
    expected_target = int(round(0.25 * 10))
    assert info["target_heavy_rain_count"] == expected_target
    assert info["final_heavy_rain_count"] == expected_target
    assert info["changed_weather_rows"] == info["rows_to_relabel"]
    # original unchanged
    assert test["weather"].isna().sum() == 2


def test_classification_boundaries():
    assert classify_psi(0.0) == "no drift"
    assert classify_psi(0.0999) == "no drift"
    assert classify_psi(0.1) == "monitor"
    assert classify_psi(0.2) == "monitor"
    assert classify_psi(0.2001) == "significant drift"


def test_real_report_matches_expected_counts_and_is_deterministic(tmp_path: Path):
    r1 = compute_drift_report()
    r2 = compute_drift_report()
    # deterministic
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    # actual counts
    assert r1["missing_weather_counts"]["train_missing_weather"] == 193
    assert r1["missing_weather_counts"]["train_rows"] == 9568
    assert r1["missing_weather_counts"]["test_missing_weather"] == 46
    assert r1["missing_weather_counts"]["test_rows"] == 2392
    si = r1["shift_info"]
    assert si["original_heavy_rain_count"] == 184
    assert si["target_heavy_rain_count"] == 598
    assert si["rows_to_relabel"] == 414
    assert si["final_heavy_rain_count"] == 598
    # original files unchanged
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    assert len(train) == 9568
    assert len(test) == 2392
    assert int(test["weather"].isna().sum()) == 46
    assert int((test["weather"] == "heavy_rain").sum()) == 184


def test_script_reproducibility_output():
    # Run compute twice; deterministic string report too
    from mlops.drift import format_report_text
    a = format_report_text(compute_drift_report())
    b = format_report_text(compute_drift_report())
    assert a == b
