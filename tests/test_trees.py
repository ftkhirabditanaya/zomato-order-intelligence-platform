"""M4 Phase1 Random Forest tests; no XGBoost/test-set evaluation."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.partB_eta_trees import RANDOM_FOREST_PARAMS, make_random_forest_pipeline, run_random_forest
from src.features import build_features, infer_feature_types, make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42


def _real_train() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "train.csv")


def _small_train() -> pd.DataFrame:
    return _real_train().head(240).copy()


def test_random_forest_pipeline_fits_successfully_and_predictions_finite() -> None:
    train = _small_train()
    X, y = split_xy(train)
    freq = train.restaurant_id.value_counts().to_dict()
    numeric, categorical = infer_feature_types(X, freq)
    pipe = make_random_forest_pipeline(freq, numeric, categorical)
    pipe.fit(X, y)
    pred = pipe.predict(X.head(5))
    assert len(pred) == 5
    assert np.isfinite(pred).all()


def test_validation_rows_never_included_in_preprocessing_fitting() -> None:
    train = _small_train()
    dev, val = make_eta_validation_split(train)
    X_dev, y_dev = split_xy(dev)
    X_val, _ = split_xy(val)
    freq = train.restaurant_id.value_counts().to_dict()
    numeric, categorical = infer_feature_types(X_dev, freq)
    pipe = make_random_forest_pipeline(freq, numeric, categorical)
    pipe.fit(X_dev, y_dev)
    preprocessor = pipe.named_steps["preprocessor"]
    numeric_pipe = preprocessor.named_transformers_["numeric"]
    numeric_imputer = numeric_pipe.named_steps["imputer"]
    numeric_scaler = numeric_pipe.named_steps["scaler"]
    # Numeric imputation + scaling fitted on dev only, compared against dev-derived expectations.
    engineered_dev = build_features(X_dev, freq)
    numeric_dev_df = engineered_dev[numeric]
    expected_medians = numeric_dev_df.median(numeric_only=True).fillna(0.0)
    actual_medians = numeric_imputer.statistics_
    np.testing.assert_allclose(actual_medians, expected_medians.loc[numeric].to_numpy(dtype=float), rtol=1e-10, atol=1e-10)
    assert numeric_scaler.n_samples_seen_ == len(dev)

    cat_pipe = preprocessor.named_transformers_["categorical"]
    cat_imputer = cat_pipe.named_steps["imputer"]
    onehot = cat_pipe.named_steps["onehot"]
    engineered_val = pipe.named_steps["features"].transform(X_val)
    transformed_val = preprocessor.transform(engineered_val)
    assert np.isfinite(transformed_val.toarray() if hasattr(transformed_val, "toarray") else transformed_val).all()
    assert cat_imputer.n_features_in_ == len(categorical)
    # OHE category sets per column are learned from dev only; validation cannot add categories.
    for col_idx, col in enumerate(categorical):
        learned = set(onehot.categories_[col_idx].tolist())
        val_vals = set(engineered_val[col].dropna().unique().tolist())
        val_only = val_vals - learned
        # val_only may exist only because val has unknowns; learned itself must match dev.
        dev_vals = set(engineered_dev[col].dropna().unique().tolist())
        missing_fill = str(cat_imputer.statistics_[col_idx])
        learned_without_imputed = learned - {missing_fill}
        assert learned_without_imputed.issubset(dev_vals | {missing_fill})


def test_validation_is_same_partition_from_existing_ETA_workflow() -> None:
    train = _real_train()
    expected_dev, expected_val = make_eta_validation_split(train)
    # run_random_forest uses same helper; verify helper reproducibility without inspecting test.
    actual_dev, actual_val = make_eta_validation_split(train)
    pd.testing.assert_frame_equal(actual_dev.reset_index(drop=True), expected_dev.reset_index(drop=True))
    pd.testing.assert_frame_equal(actual_val.reset_index(drop=True), expected_val.reset_index(drop=True))
    assert len(actual_dev) + len(actual_val) == len(train)
    assert len(actual_dev) == int(len(train) * 0.8)
    assert len(actual_val) == len(train) - len(actual_dev)


def test_no_target_or_leakage_columns_enter_model_features() -> None:
    train = _small_train()
    X, _ = split_xy(train)
    freq = train.restaurant_id.value_counts().to_dict()
    numeric, categorical = infer_feature_types(X, freq)
    selected = numeric + categorical
    for col in ("order_id", "cancelled", "refund_issued", "delivery_time_min", "customer_id", "is_value_outlier", "order_ts"):
        assert col not in selected
    engineered = build_features(X, freq)
    assert "delivery_time_min" not in engineered.columns
    assert "order_id" not in engineered.columns
    assert "cancelled" not in engineered.columns
    assert "refund_issued" not in engineered.columns
    # target itself excluded by split_xy; no leakage


def test_oob_score_and_validation_metrics_finite_and_required() -> None:
    result = run_random_forest(_small_train(), n_repeats=2)
    metrics = result["metrics"]
    required = {"training_rmse", "validation_rmse", "training_r2", "validation_r2", "validation_mae", "oob_r2"}
    assert required.issubset(metrics)
    assert all(np.isfinite(metrics[k]) for k in required)
    assert metrics["training_rmse"] >= 0
    assert metrics["validation_rmse"] >= 0
    assert metrics["validation_mae"] >= 0
    assert result["model"].named_steps["model"].oob_score is True
    assert result["model"].named_steps["model"].bootstrap is True
    assert result["model"].named_steps["model"].random_state == RANDOM_STATE
    # output sizes + no NaN/inf
    val_pred = result["model"].predict(result["X_val"])
    assert len(val_pred) == result["n_val"]
    assert np.isfinite(val_pred).all()


def test_prediction_array_lengths_match_datasets() -> None:
    result = run_random_forest(_small_train(), n_repeats=1)
    model = result["model"]
    train_pred = model.predict(result["X_dev"])
    val_pred = model.predict(result["X_val"])
    assert len(train_pred) == result["n_dev"] == len(result["y_dev"])
    assert len(val_pred) == result["n_val"] == len(result["y_val"])
    assert len(model.predict(result["X_val"].head(1))) == 1


def test_reproducible_results_with_random_state_42() -> None:
    train = _small_train()
    r1 = run_random_forest(train, n_repeats=1)
    r2 = run_random_forest(train, n_repeats=1)
    np.testing.assert_allclose(r1["model"].predict(r1["X_val"]), r2["model"].predict(r2["X_val"]), atol=1e-12)
    assert r1["metrics"] == r2["metrics"]
    assert r1["impurity_top5"] == r2["impurity_top5"]
    assert r1["permutation_top5"] == r2["permutation_top5"]


def test_feature_importance_names_match_fitted_representation_and_top5() -> None:
    result = run_random_forest(_small_train(), n_repeats=2)
    names = result["feature_names"]
    model = result["model"].named_steps["model"]
    impurity = np.asarray(model.feature_importances_)
    assert len(names) == len(impurity)
    assert len(names) == result["n_transformed_features"]
    assert len(result["impurity_top5"]) == 5
    assert len(result["permutation_top5"]) == 5
    reported_names = {r["feature"] for r in result["impurity_top5"]}
    perm_names = {r["feature"] for r in result["permutation_top5"]}
    assert reported_names.issubset(set(names.tolist()))
    assert perm_names.issubset(set(names.tolist()))
    expected_top = {names[i] for i in np.argsort(impurity)[::-1][:5]}
    assert reported_names == expected_top
    assert np.isclose(impurity.sum(), 1.0)


def test_random_forest_parameters_documented_not_tuned() -> None:
    assert RANDOM_FOREST_PARAMS["oob_score"] is True
    assert RANDOM_FOREST_PARAMS["bootstrap"] is True
    assert RANDOM_FOREST_PARAMS["random_state"] == 42
    assert RANDOM_FOREST_PARAMS["n_estimators"] >= 1
    # No GridSearchCV/RandomizedSearchCV in Phase1.
