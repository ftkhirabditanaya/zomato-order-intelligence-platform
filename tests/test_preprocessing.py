"""Milestone 2 reusable preprocessing tests; no Milestone 3+ model testing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.features import build_features, make_eta_pipeline, make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_split_xy_removes_target_and_leakage_but_keeps_order_ts_input() -> None:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    X, y = split_xy(train)
    assert "order_ts" in X.columns  # raw input needed to derive hour features
    for col in ("delivery_time_min", "order_id", "cancelled", "refund_issued", "customer_id", "is_value_outlier"):
        assert col not in X.columns
    assert "order_ts" not in build_features(X, train.restaurant_id.value_counts().to_dict()).columns
    assert np.isfinite(y).all()
    assert len(X) == len(y) == len(train)


def test_eta_validation_split_defined_once_semantics() -> None:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    dev, val = make_eta_validation_split(train)
    assert len(dev) + len(val) == len(train)
    assert len(dev) == int(len(train) * 0.8)
    assert len(val) == len(train) - len(dev)
    assert not any(dev.order_id.isin(val.order_id)) if len(dev) and len(val) else True
    # no test set input; no stratification; random_state42 handled inside helper.


def test_make_eta_pipeline_feature_first_unknown_and_pdna_compatible() -> None:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv").head(80).copy()
    X, y = split_xy(train)
    freq_counts = train.restaurant_id.value_counts().to_dict()
    engineered = build_features(X, freq_counts)
    numeric = [c for c in engineered.columns if pd.api.types.is_numeric_dtype(engineered[c])]
    categorical = [c for c in engineered.columns if c not in numeric]
    pipe = make_eta_pipeline(LinearRegression(), freq_counts, numeric, categorical, drop_first=True, sparse_output=True)
    assert pipe.steps[0][0] == "features"
    assert pipe.named_steps["features"].kw_args["freq_counts"] == freq_counts
    assert pipe.named_steps["preprocessor"].transformers[0][1].named_steps["imputer"].strategy == "median"
    assert pipe.named_steps["preprocessor"].transformers[1][1].named_steps["imputer"].strategy == "most_frequent"
    ohe = pipe.named_steps["preprocessor"].transformers[1][1].named_steps["onehot"]
    assert ohe.handle_unknown == "ignore"
    assert ohe.drop == "first"
    pipe.fit(X, y)
    # no pd.NA leakage into scikit-learn; no exception; unknown incoming category safe
    X_new = X.head(1).copy()
    X_new.loc[X_new.index[0], "weather"] = pd.NA
    X_new.loc[X_new.index[0], "restaurant_id"] = 999999999
    X_new.loc[X_new.index[0], "city"] = "unknown_city"
    pred = pipe.predict(X_new)
    assert len(pred) == 1 and np.isfinite(pred).all()
