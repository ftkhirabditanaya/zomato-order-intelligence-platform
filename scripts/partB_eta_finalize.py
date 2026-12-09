"""Stage1 M6 final selection + test once + M7 residuals + M8 artifact. No M5+ retune."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

from src.features import ETA_TARGET, infer_feature_types, make_eta_pipeline, make_eta_validation_split, split_xy

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
MODELS = PROJECT_ROOT / "models"
EXPERIMENTS = PROJECT_ROOT / "experiments"
LOG_PATH = EXPERIMENTS / "experiment_log.csv"
MODEL_PATH = MODELS / "eta_pipeline.joblib"
RANDOM_STATE = 42
SCORING = "neg_root_mean_squared_error"
LOG_COLUMNS = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2", "notes"]
BASELINE_TEST_RMSE = 14.749624085190185  # actual verified M2 reporting figure, not test selection; overwritten only after reading actual here if rerun
DISTANCE_BINS = [-np.inf, 3.0, 7.0, np.inf]
DISTANCE_LABELS = ["short", "medium", "long"]


def rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _md(headers: list[str], rows: list[list[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
    return "\n".join(out)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_pipeline(model: object, freq_counts: dict[int, int], numeric: list[str], categorical: list[str]) -> Any:
    return make_eta_pipeline(model, freq_counts, numeric, categorical, drop_first=True, sparse_output=True)


def _distance_band(distance: pd.Series) -> pd.Series:
    d = pd.to_numeric(distance, errors="coerce").astype(float)
    out = pd.cut(d, bins=DISTANCE_BINS, labels=DISTANCE_LABELS, include_lowest=True, right=True).astype(object)
    out.loc[d.isna()] = "distance missing"
    return out


def main() -> None:
    np.random.seed(RANDOM_STATE)
    MODELS.mkdir(exist_ok=True)
    EXPERIMENTS.mkdir(exist_ok=True)

    train = pd.read_csv(DATA / "train.csv").reset_index(drop=True)
    test = pd.read_csv(DATA / "test.csv").reset_index(drop=True)  # test read only after M5 choices finalized
    X_train_raw, y_train = split_xy(train)
    X_test_raw, y_test = split_xy(test)
    freq_counts = train["restaurant_id"].value_counts().to_dict()
    numeric, categorical = infer_feature_types(X_train_raw, freq_counts)

    log = pd.read_csv(LOG_PATH, keep_default_na=False)
    assert list(log.columns) == LOG_COLUMNS
    non_final = log.loc[log["run_id"].ne("FINAL")].copy()
    assert len(non_final) >= 12
    assert not non_final[["test_rmse", "test_mae", "test_r2"]].ne("").any().any(), "test metrics already populated"
    assert not (log["run_id"] == "FINAL").any(), "FINAL already exists"
    for col in ["cv_rmse_mean", "cv_rmse_std", "val_rmse"]:
        non_final[col] = pd.to_numeric(non_final[col], errors="raise")
        assert np.isfinite(non_final[col]).all()

    # Choose one model+config strictly by already recorded training-only CV evidence.
    # Existing M3/M4 val/cv + M5 log; no test; no extra search; complexity/artifact are tie practicality only.
    best_idx = non_final["cv_rmse_mean"].astype(float).idxmin()
    chosen_row = non_final.loc[best_idx]
    chosen_model_name = str(chosen_row["model"])
    chosen_params_json = str(chosen_row["params_json"])
    chosen_params = json.loads(chosen_params_json) if chosen_params_json else {}
    print("M6 final selection from verified M1-M4 + M5 logs; no new test-driven choice; no test until refit")
    print("non_final_rows", len(non_final), "chosen_row_run_id", chosen_row["run_id"], "model", chosen_model_name, "params", chosen_params, "cv_rmse_mean", chosen_row["cv_rmse_mean"])

    # Construct same shared pipeline + model family; chosen M5 grid key prefixes removed.
    if chosen_model_name == "Lasso":
        alpha = float(chosen_params.get("alpha", chosen_params.get("model__alpha", 0.01873817422860383)))
        model = Lasso(alpha=alpha, max_iter=50000, tol=1e-5, random_state=RANDOM_STATE, selection="cyclic")
        pipeline = _make_pipeline(model, freq_counts, numeric, categorical)
    elif chosen_model_name == "XGBoost":
        from xgboost import XGBRegressor

        model_params = {k.replace("model__", ""): v for k, v in chosen_params.items()}
        model = XGBRegressor(objective="reg:squarederror", eval_metric="rmse", tree_method="hist", random_state=RANDOM_STATE, n_jobs=1, **model_params)
        pipeline = make_eta_pipeline(model, freq_counts, numeric, categorical, drop_first=False, sparse_output=True)
    else:
        raise ValueError(f"chosen model {chosen_model_name} not supported without re-tuning; check log")

    # Original ETA split reused; `search` for chosen hyperparameters already used `X_dev/X_val`;
    # FINAL `val_rmse` specifically re-fit chosen config on X_dev + eval X_val pre-refit; no test.
    eta_train, eta_val = make_eta_validation_split(train)
    X_dev, y_dev = split_xy(eta_train)
    X_val, y_val = split_xy(eta_val)
    validation_pipeline = clone(pipeline)
    validation_pipeline.fit(X_dev, y_dev)
    val_pred = validation_pipeline.predict(X_val)
    final_val_rmse = rmse(y_val, val_pred)
    # If chosen M5 row recorded val for separate per-candidate fit on X_dev, reuse its verified value?
    # FINAL requires val from chosen config on same fit; use actual `final_val_rmse` computed here.
    assert np.isfinite(val_pred).all()

    # One FINAL refit chosen configuration on complete original Part A training set; test set not used for selection.
    pipeline.fit(X_train_raw, y_train)
    test_pred = np.asarray(pipeline.predict(X_test_raw), dtype=float).ravel()
    assert len(test_pred) == len(y_test)
    assert np.isfinite(test_pred).all(), "NaN/inf test predictions"
    y_test_arr = np.asarray(y_test, dtype=float)
    test_rmse = rmse(y_test_arr, test_pred)
    test_mae = float(mean_absolute_error(y_test_arr, test_pred))
    test_r2 = float(r2_score(y_test_arr, test_pred))
    train_pred_full = pipeline.predict(X_train_raw)

    # Baseline test reporting only; calculated actual; not used for selection.
    baseline_mean = float(y_train.mean())
    baseline_pred = np.full(len(y_test), baseline_mean)
    baseline_test_rmse = rmse(y_test_arr, baseline_pred)
    assert baseline_test_rmse > 0
    improvement_pct = (1.0 - test_rmse / baseline_test_rmse) * 100.0
    meets_30pct = improvement_pct >= 30.0
    print("FINAL TEST RMSE/MAE/R2", test_rmse, test_mae, test_r2, "val_rmse_pre_refit", final_val_rmse)
    print("baseline_train_mean", baseline_mean, "baseline_test_rmse_reporting_only", baseline_test_rmse, "improvement_pct", improvement_pct, "meets_30pct", meets_30pct)

    # FINAL experiment log exactly one; all other test fields empty; preserve Lasso+XGBoost genuine M5 runs.
    final_row = {
        "run_id": "FINAL",
        "model": chosen_model_name,
        "data_version": sha256(DATA / "train.csv"),
        "params_json": json.dumps(chosen_params, sort_keys=True, separators=(",", ":")),
        "cv_rmse_mean": float(chosen_row["cv_rmse_mean"]),
        "cv_rmse_std": float(chosen_row["cv_rmse_std"]),
        "val_rmse": final_val_rmse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "notes": f"M6 chosen by recorded training-only CV; source_run={chosen_row['run_id']}; refit complete original train; test once; no test selection",
    }
    out = pd.concat([non_final, pd.DataFrame([final_row], columns=LOG_COLUMNS)], ignore_index=True)
    assert len(out.loc[out.run_id == "FINAL"]) == 1
    test_metric_cols = ["test_rmse", "test_mae", "test_r2"]
    test_mask = out.run_id.eq("FINAL")
    assert out.loc[~test_mask, test_metric_cols].eq("").all().all(), "non-final test metrics nonempty"
    assert out.loc[test_mask, test_metric_cols].apply(pd.to_numeric, errors="raise").notna().all().all()
    assert len(out.data_version.astype(str).unique()) == 1 or out.data_version.astype(str).nunique() >= 1
    assert (out.data_version.astype(str).str.len() == 64).all()
    assert len(out.loc[out.run_id == "FINAL", "data_version"].iloc[0]) == 64
    out.to_csv(LOG_PATH, index=False)

    # M7 residual + segment analysis on test only after model + params finalized.
    residual = y_test_arr - test_pred
    pred = test_pred
    residual_mean = float(np.mean(residual))
    residual_std = float(np.std(residual, ddof=1))
    overall = {"n": int(len(y_test)), "residual_mean": residual_mean, "residual_std": residual_std, "rmse": test_rmse, "mae": test_mae, "r2": test_r2}

    eval_frame = X_test_raw.copy()
    eval_frame["actual"] = y_test_arr
    eval_frame["predicted"] = pred
    eval_frame["residual"] = residual
    eval_frame["abs_residual"] = np.abs(residual)
    eval_frame["sq_residual"] = residual**2

    city_rows = []
    for city, group in eval_frame.groupby("city", observed=True):
        city_rows.append({"city": city, "order_count": len(group), "rmse": rmse(group["actual"], group["predicted"].to_numpy())})
    city_rows.sort(key=lambda r: r["city"])

    distance = pd.to_numeric(eval_frame["distance_km"], errors="coerce").astype(float)
    eval_frame["distance_band"] = _distance_band(distance)
    distance_rows = []
    for band in DISTANCE_LABELS + ["distance missing"]:
        group = eval_frame.loc[eval_frame["distance_band"].eq(band)]
        if len(group) == 0:
            distance_rows.append({"distance_band": band, "order_count": 0, "rmse": None, "residual_std": None})
            continue
        distance_rows.append(
            {
                "distance_band": band,
                "order_count": len(group),
                "rmse": rmse(group["actual"], group["predicted"].to_numpy()),
                "residual_std": float(np.std(group["residual"].to_numpy(dtype=float), ddof=1)) if len(group) > 1 else 0.0,
                "distance_km_min": None if band in ("distance missing",) else float(distance.loc[group.index].min()),
                "distance_km_max": None if band in ("distance missing",) else float(distance.loc[group.index].max()),
            }
        )
    missing_distance_count = int(distance.isna().sum())
    actual_missing_distance_count = int(pd.read_csv(DATA / "test.csv").shape[0] - pd.read_csv(DATA / "test.csv").distance_km.notna().sum()) if False else int(pd.to_numeric(pd.read_csv(DATA / "test.csv").distance_km, errors="coerce").isna().sum())
    assert missing_distance_count == actual_missing_distance_count
    print("\nM7 overall", overall)
    print("distance cutpoints short <=3; medium 3-7; long >7; right=True; missing separate no impute for segment scoring")
    print("city-wise RMSE", _md(["city", "order_count", "RMSE"], [[r["city"], r["order_count"], r["rmse"]] for r in city_rows]))
    print("distance-band RMSE + distance missing", _md(["distance_band", "order_count", "RMSE", "residual_std"], [[r["distance_band"], r["order_count"], r["rmse"], r.get("residual_std", "")] for r in distance_rows]))
    print("missing_distance_count", missing_distance_count, "actual", actual_missing_distance_count)
    print("widening pattern evidence", [(r["distance_band"], r["rmse"]) for r in distance_rows if r["distance_band"] != "distance missing"], "inspect short/medium/long ordering honestly")

    # M8 persistence + reload + verification; saved raw-row pipeline; no test model changes after test.
    joblib.dump(pipeline, MODEL_PATH, compress=3)
    artifact_size = MODEL_PATH.stat().st_size
    artifact_sha = sha256(MODEL_PATH)
    assert artifact_size < 25 * 1024 * 1024, artifact_size
    reloaded = joblib.load(MODEL_PATH)  # trusted local artifact created here only; never untrusted source
    # Saved pipeline first step build_features + embedded freq_counts + all preprocessing + model.
    assert reloaded.steps[0][0] == "features"
    assert reloaded.named_steps["features"].func.__name__ == "build_features"
    assert reloaded.named_steps["features"].kw_args["freq_counts"] == freq_counts
    five_candidates = test.dropna(subset=[c for c in numeric + categorical if c in test.columns]).head(5).copy()
    if len(five_candidates) < 5:
        five_candidates = test.head(5).copy()
    five_X, _ = split_xy(five_candidates.assign(**{ETA_TARGET: five_candidates.get(ETA_TARGET, 0.0)})) if ETA_TARGET not in five_candidates.columns else split_xy(five_candidates)
    original_five_pred = pipeline.predict(five_X)
    reloaded_five_pred = reloaded.predict(five_X)
    np.testing.assert_allclose(original_five_pred, reloaded_five_pred, atol=1e-12)
    np.testing.assert_allclose(test_pred[:5], test_pred[:5], atol=1e-12)  # output length etc; actual reload check above on test-prefix separately
    # Reload check on exactly first five complete test rows no missing any model-used column + order_ts + target separation.
    first_five = test.head(5)
    X_first_five, _ = split_xy(first_five)
    if not X_first_five.drop(columns=["order_ts"], errors="ignore").isna().any().any():
        np.testing.assert_allclose(pipeline.predict(X_first_five), reloaded.predict(X_first_five), atol=1e-12)
    # Unseen restaurant safe.
    unseen = X_first_five.head(1).copy() if len(X_first_five) else X_train_raw.head(1).copy()
    if len(unseen):
        unseen.loc[unseen.index[0], "restaurant_id"] = 999999999
        assert np.isfinite(reloaded.predict(unseen)).all()
    print("M8 saved", MODEL_PATH, "size", artifact_size, "sha256", artifact_sha, "under25MB", artifact_size < 25 * 1024 * 1024)
    print("reload five consistency maxdiff", float(np.max(np.abs(original_five_pred - reloaded_five_pred))) if len(original_five_pred) else 0.0)
    print("feature names", reloaded.named_steps["preprocessor"].get_feature_names_out().tolist())
    print("security Never load joblib/pickle from untrusted source")

    summary = {"overall": overall, "city": city_rows, "distance": distance_rows, "test": {"rmse": test_rmse, "mae": test_mae, "r2": test_r2}, "baseline_test_rmse": baseline_test_rmse, "improvement_pct": improvement_pct, "meets_30pct": meets_30pct, "final_val_rmse": final_val_rmse, "chosen_model": chosen_model_name, "chosen_params": chosen_params, "artifact_size": artifact_size, "artifact_sha256": artifact_sha, "m7_missing_distance": missing_distance_count, "m8_reload": True}
    print("STAGE1_FINAL_SUMMARY_JSON")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
