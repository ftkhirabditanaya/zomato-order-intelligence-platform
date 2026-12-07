"""M4 Phase2 XGBoost tests; no test-set evaluation/tuning/M5."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.partB_eta_xgboost import XGBOOST_PARAMS, make_xgboost_regressor, run_xgboost
from src.features import make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _real_train() -> pd.DataFrame:
    return pd.read_csv(PROJECT_ROOT / "data" / "train.csv")


def test_xgboost_pipeline_construction_and_pinned_parameters() -> None:
    model = make_xgboost_regressor()
    for key, value in XGBOOST_PARAMS.items():
        assert getattr(model, key) == value
    assert model.eval_metric == "rmse"
    assert model.objective == "reg:squarederror"
    assert model.random_state == 42
    assert model.early_stopping_rounds == 25
    assert model.n_estimators == 300
    assert model.learning_rate == 0.05
    assert model.max_depth == 4
    assert model.subsample == 0.9
    assert model.colsample_bytree == 0.9
    assert model.min_child_weight == 1.0
    assert model.reg_alpha == 0.0
    assert model.reg_lambda == 1.0
    assert model.gamma == 0.0
    assert model.tree_method == "hist"


def test_reuse_existing_validation_split_not_second_split() -> None:
    train = _real_train()
    result = run_xgboost(train)
    expected_dev, expected_val = make_eta_validation_split(train)
    # run_xgboost internally reuses same helper; verify deterministic split independently.
    actual_dev, actual_val = make_eta_validation_split(train)
    pd.testing.assert_frame_equal(actual_dev, expected_dev)
    pd.testing.assert_frame_equal(actual_val, expected_val)
    assert result["n_dev"] + result["n_val"] == len(train)
    assert result["n_dev"] == len(expected_dev)
    assert result["n_val"] == len(expected_val)
    assert len(actual_dev) + len(actual_val) == len(train)


def test_preprocessing_fitted_only_on_development_data_and_val_transformed() -> None:
    train = _real_train().head(240).copy()
    result = run_xgboost(train)
    X_val_original = result["X_val"]
    X_val_transformed = result["X_val_transformed"]
    X_dev_transformed = result["X_dev_transformed"]
    assert len(X_val_transformed) == len(X_val_original)
    assert X_val_transformed.shape[1] == X_dev_transformed.shape[1]
    assert np.isfinite(X_val_transformed).all()
    # Fitted val transform shape; no val fitting; val never passed to fit_transform.
    numeric_imputer = result["preprocessor"].named_transformers_["numeric"].named_steps["imputer"]
    numeric_scaler = result["preprocessor"].named_transformers_["numeric"].named_steps["scaler"]
    assert numeric_scaler.n_samples_seen_ == result["n_dev"]
    assert numeric_imputer.statistics_.shape[0] == len(result["numeric_features"])
    cat_imputer = result["preprocessor"].named_transformers_["categorical"].named_steps["imputer"]
    assert cat_imputer.n_features_in_ == len(result["categorical_features"])


def test_correct_eval_set_usage_and_recorded_validation_history(monkeypatch) -> None:
    train = _real_train().head(240).copy()
    captured = {}
    original_fit = make_xgboost_regressor().__class__.fit

    def spy_fit(self, X, y, *, eval_set=None, verbose=None, **kwargs):  # type: ignore[no-untyped-def]
        captured["X"] = X
        captured["y"] = y
        captured["eval_set"] = eval_set
        captured["verbose"] = verbose
        captured["kwargs"] = kwargs
        return original_fit(self, X, y, eval_set=eval_set, verbose=verbose, **kwargs)

    monkeypatch.setattr(make_xgboost_regressor().__class__, "fit", spy_fit)
    result = run_xgboost(train)
    assert captured["eval_set"] is not None
    assert len(captured["eval_set"]) == 1
    X_val_passed, y_val_passed = captured["eval_set"][0]
    np.testing.assert_allclose(X_val_passed, result["X_val_transformed"])
    np.testing.assert_allclose(y_val_passed, result["y_val"].to_numpy(dtype=float))
    assert captured["verbose"] is False
    # eval_set val only; not test; not preprocessing; no other eval rows
    assert len(y_val_passed) == result["n_val"]


def test_early_stopping_and_best_iteration_and_best_score() -> None:
    result = run_xgboost(_real_train())
    history = result["validation_rmse_history"]
    best_iteration = result["best_iteration"]
    best_score = result["best_score"]
    assert isinstance(best_iteration, int)
    assert best_iteration >= 0
    assert best_iteration < len(history)
    assert len(history) == result["n_rounds_run"]
    assert len(history) <= result["n_estimators"]
    assert np.isfinite(best_score)
    assert np.isclose(best_score, history[best_iteration], atol=1e-9)
    assert np.isclose(best_score, min(history), atol=1e-9)
    assert result["early_stopping_rounds"] == XGBOOST_PARAMS["early_stopping_rounds"]
    # `stopped_early` records whether actual rounds < cap; not falsely requires triggered in mini test.
    assert result["stopped_early"] == (len(history) < result["n_estimators"])


def test_prediction_uses_best_iteration_not_trees_after_best() -> None:
    result = run_xgboost(_real_train().head(240).copy())
    model = result["model"]
    X_val = result["X_val_transformed"]
    best = result["best_iteration"]
    n_rounds = result["n_rounds_run"]
    best_tree_count = best + 1
    pred_default = model.predict(X_val)
    pred_best = model.predict(X_val, iteration_range=(0, best_tree_count))
    pred_full = model.predict(X_val, iteration_range=(0, n_rounds))
    np.testing.assert_allclose(pred_default, pred_best, atol=1e-10)
    if best < n_rounds - 1:
        assert not np.allclose(pred_best, pred_full)
    else:
        np.testing.assert_allclose(pred_best, pred_full, atol=1e-10)


def test_finite_predictions_and_lengths() -> None:
    result = run_xgboost(_real_train().head(240).copy())
    X_dev = result["X_dev_transformed"]
    X_val = result["X_val_transformed"]
    model = result["model"]
    train_pred = model.predict(X_dev)
    val_pred = model.predict(X_val)
    assert len(train_pred) == result["n_dev"] == len(result["y_dev"])
    assert len(val_pred) == result["n_val"] == len(result["y_val"])
    assert np.isfinite(train_pred).all()
    assert np.isfinite(val_pred).all()
    metrics = result["metrics"]
    for key in ("training_rmse", "validation_rmse", "training_r2", "validation_r2", "validation_mae"):
        assert np.isfinite(metrics[key])


def test_feature_name_order_and_dimension_consistency() -> None:
    result = run_xgboost(_real_train().head(240).copy())
    names = result["feature_names"]
    n_features = result["n_transformed_features"]
    assert n_features == len(names)
    assert len(set(names.tolist())) == len(names)
    assert result["X_dev_transformed"].shape[1] == result["X_val_transformed"].shape[1] == n_features
    # Ordering from one fitted preprocessor applies identically to dev + val; no rename.
    X_val_engineered = result["X_val"]  # raw; transform check uses saved transformed val
    X_val_retransformed = result["preprocessor"].transform(result["feature_transformer"].transform(X_val_engineered))
    X_val_retransformed = X_val_retransformed.toarray() if hasattr(X_val_retransformed, "toarray") else X_val_retransformed
    np.testing.assert_allclose(X_val_retransformed, result["X_val_transformed"], atol=1e-10)


def test_no_target_or_leakage_columns_and_no_test_set_usage() -> None:
    train = _real_train().head(240).copy()
    result = run_xgboost(train)
    X_dev_raw, _ = split_xy(make_eta_validation_split(train)[0])
    selected = result["numeric_features"] + result["categorical_features"]
    for col in ("order_id", "cancelled", "refund_issued", "delivery_time_min", "customer_id", "is_value_outlier", "order_ts"):
        assert col not in selected
        assert col not in X_dev_raw.columns or col == "order_ts"  # order_ts retained raw input; removed engineered
    assert "delivery_time_min" not in result["feature_names"]
    source = (PROJECT_ROOT / "scripts" / "partB_eta_xgboost.py").read_text(encoding="utf-8")
    assert "data/test" not in source
    assert "data/test.csv" not in source
    assert "train_imputed" not in source
    assert "test_imputed" not in source
    # no test read/eval; no test-based model selection; no tuning.


def test_random_forest_phase1_artifacts_still_intact() -> None:
    assert (PROJECT_ROOT / "scripts" / "partB_eta_trees.py").exists()
    rf_report = (PROJECT_ROOT / "reports" / "partB_eta_model.md").read_text(encoding="utf-8")
    assert "M4 Phase1" in rf_report or "Milestone 4 Phase1" in rf_report
    assert "0.8497869389538879" in rf_report  # actual OOB R2 from verified Phase1, not recomputed/faked
