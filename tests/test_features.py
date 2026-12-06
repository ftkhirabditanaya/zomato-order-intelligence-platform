"""Milestone 1 tests: feature engineering, leakage, unknowns, FunctionTransformer."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import FunctionTransformer

from src.features import build_features

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_sample(**overrides: object) -> pd.DataFrame:
    base = {
        "order_id": 100001,
        "customer_id": 7,
        "restaurant_id": 1,
        "order_ts": "2026-01-01 18:00",
        "city": " bengaluru ",
        "items": 2,
        "order_value_inr": 1000.0,
        "distance_km": 5.0,
        "prep_time_min": 20.0,
        "rider_load": 1.0,
        "weather": "clear",
        "payment_mode": "upi",
        "promo_used": 0,
        "delivery_time_min": 50.0,
        "cancelled": 0,
        "refund_issued": 0,
        "is_value_outlier": 0,
    }
    base.update(overrides)
    return pd.DataFrame([base])


def test_input_dataframe_not_mutated_and_row_alignment_preserved() -> None:
    sample = make_sample()
    original = sample.copy(deep=True)
    original_index = sample.index.copy()
    out = build_features(sample, {1: 7})
    pd.testing.assert_frame_equal(sample, original)
    assert len(out) == len(sample) == 1
    assert out.index.equals(original_index)
    assert out.loc[out.index[0], "order_value_inr"] == 1000.0


def test_restaurant_join_and_no_row_multiplication() -> None:
    out = build_features(make_sample(restaurant_id=1), {1: 7})
    assert len(out) == 1
    assert out.loc[out.index[0], "cuisine"] == "Desserts"
    assert out.loc[out.index[0], "rating"] == pytest.approx(3.9)
    assert out.loc[out.index[0], "avg_prep_min"] == pytest.approx(21.8)
    assert out.loc[out.index[0], "price_tier"] == 2
    assert out.loc[out.index[0], "city"] == "Bengaluru"


def test_unknown_and_missing_restaurant_safe() -> None:
    unknown = build_features(make_sample(restaurant_id=999999999), {1: 7})
    assert len(unknown) == 1
    assert unknown.loc[unknown.index[0], "restaurant_frequency"] == 0
    assert pd.isna(unknown.loc[unknown.index[0], "cuisine"])
    assert pd.isna(unknown.loc[unknown.index[0], "rating"])

    missing = build_features(make_sample(restaurant_id=np.nan), {1: 7})
    assert len(missing) == 1
    assert missing.loc[missing.index[0], "restaurant_frequency"] == 0
    assert pd.isna(missing.loc[missing.index[0], "cuisine"])


def test_hour_extraction_and_peak_boundaries() -> None:
    sample = pd.DataFrame(
        [
            make_sample(order_ts=f"2026-01-01 {h:02d}:00").iloc[0].to_dict()
            for h in (18, 19, 21, 22)
        ]
    )
    out = build_features(sample, {1: 7}).reset_index(drop=True)
    assert out["hour"].tolist() == [18, 19, 21, 22]
    assert out["is_peak_hour"].tolist() == [0, 1, 1, 0]


def test_cyclical_encoding_numerically_correct() -> None:
    out = build_features(make_sample(order_ts="2026-01-01 18:00"), {1: 7})
    row = out.iloc[0]
    assert row["hour"] == 18
    assert row["hour_sin"] == pytest.approx(np.sin(2 * np.pi * 18 / 24))
    assert row["hour_cos"] == pytest.approx(np.cos(2 * np.pi * 18 / 24))
    midnight = build_features(make_sample(order_ts="2026-01-01 00:00"), {1: 7}).iloc[0]
    assert midnight["hour_sin"] == pytest.approx(0.0, abs=1e-12)
    assert midnight["hour_cos"] == pytest.approx(1.0)


def test_existing_partA_timestamp_and_raw_order_value_formats_compatible() -> None:
    sample = make_sample(order_value_inr="INR 1,000", order_ts="01/01/2026 19:00", weather="NA")
    out = build_features(sample, {1: 7}).iloc[0]
    assert out["order_value_inr"] == 1000.0
    assert out["hour"] == 19
    assert out["is_peak_hour"] == 1
    assert pd.isna(out["weather"])
    assert out["distance_rain_interaction"] == 0.0

    iso = build_features(make_sample(order_ts="2026-01-01T21:00:00"), {1: 7}).iloc[0]
    assert iso["hour"] == 21
    assert iso["is_peak_hour"] == 1


def test_known_restaurant_frequency_uses_passed_dict_not_recomputed() -> None:
    out = build_features(make_sample(restaurant_id=1), {1: 7})
    assert out.loc[out.index[0], "restaurant_frequency"] == 7
    # One incoming row would have frequency 1 if recomputed; passed 7 must win.
    assert out.loc[out.index[0], "restaurant_frequency"] != 1


def test_unknown_restaurant_frequency_zero() -> None:
    out = build_features(make_sample(restaurant_id=424242), {1: 7})
    assert out.loc[out.index[0], "restaurant_frequency"] == 0


def test_interaction_feature_and_missing_distance_not_zero_filled() -> None:
    rain = build_features(make_sample(distance_km=4.0, weather="rain"), {1: 7}).iloc[0]
    clear = build_features(make_sample(distance_km=4.0, weather="clear"), {1: 7}).iloc[0]
    assert rain["distance_rain_interaction"] == pytest.approx(4.0)
    assert clear["distance_rain_interaction"] == pytest.approx(0.0)

    missing = build_features(make_sample(distance_km=np.nan, weather="rain"), {1: 7}).iloc[0]
    assert pd.isna(missing["distance_rain_interaction"])
    assert missing["distance_missing"] == 1
    assert missing["distance_bin"] == "missing"


def test_binned_feature_cutpoints_and_missing_label() -> None:
    def band(distance: float) -> str:
        return build_features(make_sample(distance_km=distance), {1: 7}).iloc[0]["distance_bin"]

    assert band(0.0) == "short"
    assert band(3.0) == "short"
    assert band(3.0001) == "medium"
    assert band(7.0) == "medium"
    assert band(7.0001) == "long"
    assert band(100.0) == "long"
    assert band(np.nan) == "missing"


def test_leakage_columns_excluded() -> None:
    out = build_features(make_sample(), {1: 7})
    for col in ("order_id", "cancelled", "refund_issued", "delivery_time_min", "order_ts"):
        assert col not in out.columns
    # documented non-feature identifier remains output but will not be model feature
    assert "customer_id" in out.columns
    assert "is_value_outlier" in out.columns


def test_function_transformer_compatibility() -> None:
    sample = make_sample()
    transformer = FunctionTransformer(build_features, kw_args={"freq_counts": {1: 7}})
    out = transformer.fit_transform(sample)
    assert isinstance(out, pd.DataFrame)
    assert len(out) == len(sample)
    assert out.loc[out.index[0], "restaurant_frequency"] == 7
    assert out.loc[out.index[0], "hour"] == 18
    assert out.loc[out.index[0], "hour_sin"] == pytest.approx(np.sin(2 * np.pi * 18 / 24))
    assert out.loc[out.index[0], "distance_bin"] == "medium"
    assert "delivery_time_min" not in out.columns


def test_real_partA_train_compatible_and_freq_counts_from_train_only() -> None:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    out = build_features(train.head(5), freq_counts)
    assert len(out) == 5
    assert out["hour"].between(0, 23).all()
    assert out["hour_sin"].notna().all()
    assert out["hour_cos"].notna().all()
    assert out["restaurant_frequency"].ge(0).all()
    assert "delivery_time_min" not in out.columns
    # no test data used; `freq_counts` supplied from train only in this test.


def test_prep_time_and_rider_load_availability_documented() -> None:
    report = (PROJECT_ROOT / "reports" / "partB_eta_model.md").read_text(encoding="utf-8")
    assert "prep_time_min" in report
    assert "rider_load" in report
    assert "available" in report.lower()
    assert "availability" in report.lower()
    # kept explicitly, not silently removed; missing handled downstream pipeline
    out = build_features(make_sample(prep_time_min=np.nan, rider_load=np.nan), {1: 7}).iloc[0]
    assert pd.isna(out["prep_time_min"])
    assert pd.isna(out["rider_load"])
