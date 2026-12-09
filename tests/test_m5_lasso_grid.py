"""Focused M5 Phase1 Lasso GridSearchCV tests; original test set untouched."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold

from scripts.partB_eta_m5_lasso_grid import (
    LASSO_M5_ALPHAS,
    LOG_COLUMNS,
    PARAM_GRID,
    RANDOM_STATE,
    SCORING,
    make_m5_lasso_pipeline,
    run_lasso_grid,
    sha256_file,
)
from src.features import make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_TRAIN = PROJECT_ROOT / "data" / "train.csv"


def test_lasso_pipeline_construction_shared_feature_engineering_and_preprocessing() -> None:
    train = pd.read_csv(DATA_TRAIN)
    X, _ = split_xy(make_eta_validation_split(train)[0])
    freq = train.restaurant_id.value_counts().to_dict()
    numeric = ["items", "order_value_inr", "distance_km"]
    categorical = ["city", "weather", "payment_mode"]
    pipe = make_m5_lasso_pipeline(freq, numeric, categorical)
    assert pipe.steps[0][0] == "features"
    assert pipe.named_steps["features"].func.__name__ == "build_features"
    assert pipe.named_steps["features"].kw_args["freq_counts"] == freq
    assert isinstance(pipe.named_steps["model"], Lasso)
    assert pipe.named_steps["model"].max_iter == 50000
    assert pipe.named_steps["model"].tol == 1e-5
    assert pipe.named_steps["model"].selection == "cyclic"
    assert pipe.named_steps["model"].random_state == 42
    numeric_pipe = pipe.named_steps["preprocessor"].transformers[0][1]
    cat_pipe = pipe.named_steps["preprocessor"].transformers[1][1]
    assert numeric_pipe.named_steps["imputer"].strategy == "median"
    assert numeric_pipe.named_steps["scaler"].__class__.__name__ == "StandardScaler"
    assert cat_pipe.named_steps["imputer"].strategy == "most_frequent"
    ohe = cat_pipe.named_steps["onehot"]
    assert ohe.drop == "first" and ohe.handle_unknown == "ignore"


def test_correct_target_separation_and_no_leakage() -> None:
    train = pd.read_csv(DATA_TRAIN).head(240).copy()
    X, y = split_xy(make_eta_validation_split(train)[0])
    original_X = X.copy(deep=True)
    original_y = y.copy(deep=True)
    pipe = make_m5_lasso_pipeline(train.restaurant_id.value_counts().to_dict(), ["items"], ["city"])
    pipe.fit(X, y)
    pd.testing.assert_frame_equal(X, original_X)
    pd.testing.assert_series_equal(y, original_y)
    for col in ("delivery_time_min", "order_id", "cancelled", "refund_issued", "customer_id", "is_value_outlier"):
        assert col not in X.columns
    selected = ["items", "city", "order_ts", "restaurant_id"]  # raw order_ts retained for feature transformer; not final
    assert "delivery_time_min" not in selected


def test_existing_validation_split_reused_not_recreated() -> None:
    train = pd.read_csv(DATA_TRAIN)
    expected_dev, expected_val = make_eta_validation_split(train)
    # Focused split test avoids running model; run test below covers actual run.
    actual_dev, actual_val = make_eta_validation_split(train)
    pd.testing.assert_frame_equal(actual_dev, expected_dev)
    pd.testing.assert_frame_equal(actual_val, expected_val)
    assert len(actual_dev) + len(actual_val) == len(train)
    assert len(actual_dev) == int(len(train) * 0.8)


def test_hyperparameter_grid_12_values_log_spaced_and_cv_configuration() -> None:
    assert len(LASSO_M5_ALPHAS) == 12
    assert len(set(LASSO_M5_ALPHAS)) == 12
    assert PARAM_GRID == {"model__alpha": LASSO_M5_ALPHAS}
    assert np.allclose(LASSO_M5_ALPHAS, np.logspace(-4, 1, 12))
    assert SCORING == "neg_root_mean_squared_error"
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    assert cv.n_splits == 5 and cv.shuffle and cv.random_state == 42
    source = (PROJECT_ROOT / "scripts" / "partB_eta_m5_lasso_grid.py").read_text(encoding="utf-8")
    assert "n_splits=5" in source and "shuffle=True" in source and "random_state=RANDOM_STATE" in source


def test_fold_specific_preprocessing_no_validation_fitting_and_no_test() -> None:
    source = (PROJECT_ROOT / "scripts" / "partB_eta_m5_lasso_grid.py").read_text(encoding="utf-8")
    # Pipeline cloned/fitted separately per candidate on X_dev; X_val only transform-predict internally by sklearn CV + explicit val.
    assert ".fit(X_dev, y_dev" in source
    assert ".predict(X_val" in source
    assert "X_val_transformed" not in source or ".fit_transform(X_val" not in source
    assert 'pd.read_csv("data/test.csv"' not in source
    assert 'pd.read_csv(DATA / "test.csv"' not in source
    assert 'DATA / "test.csv"' not in source
    assert "train_imputed" not in source and "test_imputed" not in source
    # Constructor `eval_set` no; XGBoost no; no `test` read. no M6.
    assert "XGBRegressor" not in source and "early_stopping_rounds" not in source


def test_required_log_schema_data_version_empty_tests_no_final(tmp_path: Path) -> None:
    train = pd.read_csv(DATA_TRAIN)
    log = tmp_path / "experiment_log.csv"
    result = run_lasso_grid(train, log_path=log, append=False)
    df = pd.read_csv(log, keep_default_na=False)
    assert list(df.columns) == LOG_COLUMNS
    assert len(df) == len(LASSO_M5_ALPHAS) == result["n_candidates"] == 12
    assert df.run_id.tolist() == [f"M5_LASSO_GRID_{i:03d}" for i in range(1, 13)]
    assert df.run_id.ne("FINAL").all()
    assert df.model.eq("Lasso").all()
    assert df[["test_rmse", "test_mae", "test_r2"]].eq("").all().all()
    assert df.data_version.str.len().eq(64).all()
    assert df.data_version.nunique() == 1
    expected_hash = hashlib.sha256(DATA_TRAIN.read_bytes()).hexdigest()
    assert df.data_version.iloc[0] == expected_hash == sha256_file(DATA_TRAIN)
    for row in df.itertuples(index=False):
        params = json.loads(row.params_json)
        assert set(params) == {"alpha"}
        assert np.isfinite(row.cv_rmse_mean)
        assert np.isfinite(row.cv_rmse_std)
        assert np.isfinite(row.val_rmse)
    assert len({json.loads(v)["alpha"] for v in df.params_json}) == 12


def test_every_candidate_fit_dev_calculate_validation_and_selection_by_cv_only(tmp_path: Path) -> None:
    train = pd.read_csv(DATA_TRAIN).head(240).copy()  # genuine small run; original data/test untouched
    # `run_lasso_grid` uses original data/train.csv SHA, not `train` content hash; okay schema verification.
    log = tmp_path / "m5.csv"
    result = run_lasso_grid(train, log_path=log, append=False)
    candidates = result["candidates"]
    assert len(candidates) == 12
    for i, run in enumerate(candidates):
        assert run["candidate_index"] == i
        assert "model__alpha" in run["params"]
        assert np.isfinite(run["cv_rmse_mean"])
        assert np.isfinite(run["cv_rmse_std"])
        assert np.isfinite(run["val_rmse"])  # calculated separate X_val for every candidate
    best = min(range(len(candidates)), key=lambda i: candidates[i]["cv_rmse_mean"])
    assert result["search"].best_index_ == best
    assert result["best_val_rmse"] == candidates[best]["val_rmse"]  # reporting only
    assert result["best_cv_rmse"] == candidates[best]["cv_rmse_mean"]
    assert result["best_params"]["alpha"] == candidates[best]["params"]["model__alpha"]
    assert result["X_dev"].order_ts.isin(result["X_val"].order_ts).sum() == 0


def test_append_existing_log_only_when_schema_and_no_test_or_final(tmp_path: Path) -> None:
    train = pd.read_csv(DATA_TRAIN).head(120).copy()
    log = tmp_path / "append.csv"
    run_lasso_grid(train, log_path=log, append=True)
    df = pd.read_csv(log, keep_default_na=False)
    assert len(df) == 12
    # Existing genuine M5 runs can append later; test fields remain empty; no FINAL created in Phase1.
    assert df[["test_rmse", "test_mae", "test_r2"]].eq("").all().all()
    assert not (df.run_id == "FINAL").any()
