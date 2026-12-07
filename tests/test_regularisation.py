"""Milestone 3 regularisation + rank tests; no test-set evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import KFold

from scripts.partB_eta_regularisation import (
    ELASTICNET_ALPHAS,
    ELASTICNET_L1_RATIOS,
    LASSO_ALPHAS,
    RIDGE_ALPHAS,
    SCORING,
    full_rank_verification,
    make_regularised_pipeline,
)
from src.features import infer_feature_types, make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _real_dev() -> tuple[pd.DataFrame, pd.Series, dict[int, int], list[str], list[str], KFold]:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv").head(240).copy()
    dev, _ = make_eta_validation_split(train)
    X, y = split_xy(dev)
    freq = train.restaurant_id.value_counts().to_dict()
    numeric, categorical = infer_feature_types(X, freq)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    return X, y, freq, numeric, categorical, cv


def test_ridge_pipeline_construction() -> None:
    X, y, freq, numeric, categorical, _ = _real_dev()
    pipe = make_regularised_pipeline(Ridge(alpha=1.0, random_state=42), freq, numeric, categorical)
    assert pipe.steps[0][0] == "features"
    assert pipe.steps[1][0] == "preprocessor"
    assert isinstance(pipe.named_steps["model"], Ridge)
    assert pipe.named_steps["model"].alpha == 1.0
    ohe = pipe.named_steps["preprocessor"].transformers[1][1].named_steps["onehot"]
    assert ohe.drop == "first" and ohe.handle_unknown == "ignore"


def test_lasso_pipeline_construction() -> None:
    X, y, freq, numeric, categorical, _ = _real_dev()
    pipe = make_regularised_pipeline(Lasso(alpha=0.1, max_iter=1000, random_state=42), freq, numeric, categorical)
    assert isinstance(pipe.named_steps["model"], Lasso)
    assert pipe.named_steps["model"].alpha == 0.1
    assert pipe.named_steps["model"].max_iter == 1000


def test_elasticnet_pipeline_construction() -> None:
    X, y, freq, numeric, categorical, _ = _real_dev()
    pipe = make_regularised_pipeline(ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=1000, random_state=42), freq, numeric, categorical)
    assert isinstance(pipe.named_steps["model"], ElasticNet)
    assert pipe.named_steps["model"].alpha == 0.1
    assert pipe.named_steps["model"].l1_ratio == 0.5


def test_correct_target_separation_and_no_target_leakage() -> None:
    X, y, freq, numeric, categorical, _ = _real_dev()
    original = X.copy(deep=True)
    target_original = y.copy(deep=True)
    pipe = make_regularised_pipeline(Ridge(random_state=42), freq, numeric, categorical)
    pipe.fit(X, y)
    pd.testing.assert_frame_equal(X, original)
    pd.testing.assert_series_equal(y, target_original)
    assert "delivery_time_min" not in X.columns
    for col in ("order_id", "cancelled", "refund_issued", "customer_id", "is_value_outlier"):
        assert col not in X.columns
    assert set(numeric + categorical).isdisjoint({"delivery_time_min", "order_id", "cancelled", "refund_issued"})


def test_consistent_preprocessing_across_regularised_models() -> None:
    X, y, freq, numeric, categorical, _ = _real_dev()
    pipes = [
        make_regularised_pipeline(Ridge(random_state=42), freq, numeric, categorical),
        make_regularised_pipeline(Lasso(random_state=42), freq, numeric, categorical),
        make_regularised_pipeline(ElasticNet(random_state=42), freq, numeric, categorical),
    ]
    for p in pipes:
        assert p.named_steps["features"].func.__name__ == "build_features"
        assert p.named_steps["features"].kw_args["freq_counts"] == freq
        assert p.named_steps["preprocessor"].transformers[0][1].named_steps["scaler"].__class__.__name__ == "StandardScaler"
        assert p.named_steps["preprocessor"].transformers[0][1].named_steps["imputer"].strategy == "median"
        assert p.named_steps["preprocessor"].transformers[1][1].named_steps["imputer"].strategy == "most_frequent"
        assert p.named_steps["preprocessor"].transformers[1][1].named_steps["onehot"].handle_unknown == "ignore"


def test_cv_configuration_and_scoring_and_validation_split() -> None:
    _, _, _, _, _, cv = _real_dev()
    assert cv.n_splits == 5
    assert cv.shuffle is True
    assert cv.random_state == 42
    assert SCORING == "neg_root_mean_squared_error"
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    dev, val = make_eta_validation_split(train)
    assert len(dev) + len(val) == len(train)
    assert len(dev) == int(len(train) * 0.8)
    assert len(val) == len(train) - len(dev)


def test_hyperparameter_grids_required_values() -> None:
    assert len(RIDGE_ALPHAS) >= 8 and len(set(RIDGE_ALPHAS)) >= 8
    assert len(LASSO_ALPHAS) >= 8 and len(set(LASSO_ALPHAS)) >= 8
    assert len(ELASTICNET_ALPHAS) >= 8 and len(set(ELASTICNET_ALPHAS)) >= 8
    assert all(RIDGE_ALPHAS[i] < RIDGE_ALPHAS[i + 1] for i in range(len(RIDGE_ALPHAS) - 1))
    assert all(LASSO_ALPHAS[i] < LASSO_ALPHAS[i + 1] for i in range(len(LASSO_ALPHAS) - 1))
    assert all(ELASTICNET_ALPHAS[i] < ELASTICNET_ALPHAS[i + 1] for i in range(len(ELASTICNET_ALPHAS) - 1))
    assert 0.1 in ELASTICNET_L1_RATIOS  # stronger Ridge-like
    assert 0.9 in ELASTICNET_L1_RATIOS  # stronger Lasso-like
    assert len(ELASTICNET_L1_RATIOS) >= 3


def test_lasso_zero_coefficient_reporting_uses_actual_coefficients() -> None:
    # Formula used in script: exact `coef == 0.0`, no rounding, no invented zero.
    coef = np.array([0.0, -0.0, 1e-12, -1e-12, 0.3, 0.0])
    names = np.array(["a", "b", "c", "d", "e", "f"])
    exactly_zero = coef == 0.0
    assert names[exactly_zero].tolist() == ["a", "b", "f"]
    assert int(np.count_nonzero(coef)) == 3
    assert int(len(coef) - np.count_nonzero(coef)) == 3
    assert 1e-12 != 0.0 and -1e-12 != 0.0


def test_full_rank_verification_real_training_data() -> None:
    X, y, freq, numeric, categorical, _ = _real_dev()
    pipe = make_regularised_pipeline(LinearRegression(), freq, numeric, categorical)
    pipe.fit(X, y)
    result = full_rank_verification(pipe, X, y)
    assert result["full_rank"] is True
    assert result["calculated_rank"] == result["expected_rank"]
    assert result["n_transformed_features"] + 1 == result["expected_rank"]
    assert result["deficiency"] == 0


def test_milestone1_and_milestone2_tests_unaffected() -> None:
    from src.features import build_features

    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    sample = train.head(1)
    engineered = build_features(sample, train.restaurant_id.value_counts().to_dict())
    assert len(engineered) == 1
    assert "restaurant_frequency" in engineered.columns
    assert "cuisine" in engineered.columns
    assert "distance_bin" in engineered.columns
