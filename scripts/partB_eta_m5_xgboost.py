"""M5 Phase2 only: XGBoost RandomizedSearchCV, no early stopping inside CV; no test."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from scripts.partB_eta_m5_lasso_grid import LOG_COLUMNS, SCORING, sha256_file
from src.features import infer_feature_types, make_eta_pipeline, make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
LOG_PATH = PROJECT_ROOT / "experiments" / "experiment_log.csv"
RANDOM_STATE = 42
N_ITER = 24  # >=20 actual sampled configurations
FIXED_N_ESTIMATORS = 300

PARAM_DISTRIBUTIONS = {
    "model__learning_rate": stats.loguniform(0.01, 0.3),
    "model__max_depth": stats.randint(2, 8),  # 2..7 inclusive
    "model__subsample": stats.uniform(0.6, 0.4),  # .6..1
    "model__colsample_bytree": stats.uniform(0.6, 0.4),  # .6..1
    "model__min_child_weight": stats.loguniform(0.5, 10.0),
    "model__reg_alpha": stats.loguniform(1e-4, 10.0),
    "model__reg_lambda": stats.loguniform(0.1, 10.0),
    "model__gamma": stats.uniform(0.0, 1.0),
}
FIXED_XGB_PARAMS = {
    "n_estimators": FIXED_N_ESTIMATORS,
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
    "early_stopping_rounds": None,  # MUST NOT set early stopping inside CV
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "min_child_weight": 1.0,
    "gamma": 0.0,
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _md(headers: list[str], rows: list[list[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
    return "\n".join(out)


def run_xgboost_randomized(train: pd.DataFrame, *, log_path: Path = LOG_PATH, append: bool = True, n_iter: int = N_ITER) -> dict[str, Any]:
    """RandomizedSearchCV train-only; no eval_set; no early_stopping_rounds; no test."""
    if len(train) < 20:
        raise ValueError("train too small")
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    eta_train, eta_val = make_eta_validation_split(train)
    X_dev, y_dev = split_xy(eta_train)
    X_val, y_val = split_xy(eta_val)  # separate val RMSE per candidate? Original log val for every run; compute
    numeric, categorical = infer_feature_types(X_dev, freq_counts)
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    pipeline: Pipeline = make_eta_pipeline(XGBRegressor(**FIXED_XGB_PARAMS), freq_counts, numeric, categorical, drop_first=False, sparse_output=True)
    print("M5 PHASE2 XGBoost RandomizedSearchCV only; n_iter", n_iter, "no early stopping inside CV; no test")
    print("PARAM_DISTRIBUTIONS", PARAM_DISTRIBUTIONS)
    print("FIXED_XGB_PARAMS", FIXED_XGB_PARAMS)

    search = RandomizedSearchCV(
        pipeline,
        PARAM_DISTRIBUTIONS,
        n_iter=n_iter,
        scoring=SCORING,
        n_jobs=1,
        cv=cv,
        random_state=RANDOM_STATE,
        refit=True,
        error_score="raise",
    )
    search.fit(X_dev, y_dev)  # no eval_set; no early_stopping_rounds; no test

    n_runs = len(search.cv_results_["params"])
    assert n_runs == n_iter == len(search.cv_results_["mean_test_score"])
    assert n_iter >= 20

    # Original PDF log `val_rmse` for every run on ETA-val for fit on ETA-dev.
    # We evaluate every actual sampled configuration on X_val; val not used for selecting best_index_.
    from sklearn.base import clone
    from sklearn.metrics import mean_squared_error

    candidates = []
    for i, params in enumerate(search.cv_results_["params"]):
        candidate = clone(pipeline).set_params(**params)
        candidate.fit(X_dev, y_dev)
        val_pred = candidate.predict(X_val)
        assert np.isfinite(val_pred).all()
        val_rmse = float(np.sqrt(mean_squared_error(y_val, val_pred)))
        candidates.append(
            {
                "i": i,
                "params": params,
                "cv_rmse_mean": float(-search.cv_results_["mean_test_score"][i]),
                "cv_rmse_std": float(search.cv_results_["std_test_score"][i]),
                "val_rmse": val_rmse,
            }
        )

    data_version = sha256_file(DATA / "train.csv")
    best_idx = int(search.best_index_)  # CV only; already selected before separate val; no test
    rows = []
    for rank_i, c in enumerate(candidates, start=1):
        param_values = {k.replace("model__", ""): _jsonable(v) for k, v in c["params"].items()}
        rows.append(
            {
                "run_id": f"M5_XGB_RANDOM_{rank_i:03d}",
                "model": "XGBoost",
                "data_version": data_version,
                "params_json": json.dumps(param_values, sort_keys=True, separators=(",", ":")),
                "cv_rmse_mean": c["cv_rmse_mean"],
                "cv_rmse_std": c["cv_rmse_std"],
                "val_rmse": c["val_rmse"],
                "test_rmse": "",
                "test_mae": "",
                "test_r2": "",
                "notes": "M5 Phase2 XGBoost RandomizedSearchCV; hyperparameter selection mean5foldCV only; separate val reporting; no early stopping inside CV; no test; no FINAL",
            }
        )

    if log_path.exists():
        existing = pd.read_csv(log_path, keep_default_na=False)
        if list(existing.columns) != LOG_COLUMNS:
            raise ValueError("experiment log schema mismatch")
    else:
        existing = pd.DataFrame(columns=LOG_COLUMNS)
    combined = pd.concat([existing, pd.DataFrame(rows, columns=LOG_COLUMNS)], ignore_index=True) if append else pd.DataFrame(rows, columns=LOG_COLUMNS)
    combined.to_csv(log_path, index=False)

    ranked_candidates = sorted(candidates, key=lambda z: z["cv_rmse_mean"])[:10]
    print_rows = [
        [
            c["i"],
            c["cv_rmse_mean"],
            c["cv_rmse_std"],
            c["val_rmse"],
            {k.replace("model__", ""): _jsonable(v) for k, v in c["params"].items()},
        ]
        for c in ranked_candidates
    ]
    print(_md(["i", "CV", "std", "val", "params"], print_rows))
    best_params = {k.replace("model__", ""): _jsonable(v) for k, v in search.best_params_.items()}
    print("best_params_by_CV", best_params, "best_cv_rmse", -search.best_score_, "best_index", best_idx)
    print("n_iter", n_iter, "n_runs", n_runs, "no_convergence_requirement", "no eval_set/early stopping; no test")
    return {"search": search, "candidates": candidates, "rows": rows, "best_params": best_params, "best_idx": best_idx, "n_iter": n_iter, "numeric": numeric, "categorical": categorical}


def main() -> None:
    np.random.seed(RANDOM_STATE)
    train = pd.read_csv(DATA / "train.csv")  # no test
    run_xgboost_randomized(train)


if __name__ == "__main__":
    main()
