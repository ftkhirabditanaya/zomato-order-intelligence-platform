"""Part E Task 5 drift detection.

Reference: data/train.csv
Comparisons: (a) data/test.csv, (b) shifted copy of data/test.csv.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN_CSV = PROJECT_ROOT / "data" / "train.csv"
DEFAULT_TEST_CSV = PROJECT_ROOT / "data" / "test.csv"

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]
WEATHER_FEATURE = "weather"
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4
SEED = 42

# Actual Part B leakage register/model-feature status (verified from src/features.py
# infer_feature_types + Part B reports): these six are model input features.
MODEL_FEATURE_STATUS = {
    "items": "model_feature",
    "order_value_inr": "model_feature",
    "distance_km": "model_feature",
    "prep_time_min": "model_feature",
    "rider_load": "model_feature",
    "promo_used": "model_feature",
    "weather": "model_feature",  # used by model (categorical) and also monitored as weather PSI
}


def classify_psi(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def _clean_numeric(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    return vals.dropna().astype(float)


def _bin_edges_from_reference(ref: pd.Series, n_bins: int = 10) -> np.ndarray:
    clean = _clean_numeric(ref)
    if clean.empty:
        return np.array([0.0, 1.0])
    quantiles = np.linspace(0, 1, n_bins + 1)
    edges = np.quantile(clean.to_numpy(), quantiles)
    # Drop duplicate quantile edges.
    edges = np.unique(edges)
    return edges


def psi_numeric(reference: pd.Series, actual: pd.Series, n_bins: int = 10) -> dict[str, Any]:
    ref = _clean_numeric(reference)
    act = _clean_numeric(actual)
    edges = _bin_edges_from_reference(reference, n_bins=n_bins)
    actual_bins = max(len(edges) - 1, 1)
    if len(edges) < 2:
        # single bin by definition
        expected = np.array([1.0])
        actual_shares = np.array([1.0])
        psi = 0.0
        return {
            "psi": float(psi),
            "actual_bin_count": 1,
            "edges": edges.tolist(),
            "expected_shares": expected.tolist(),
            "actual_shares": actual_shares.tolist(),
        }

    ref_counts, _ = np.histogram(ref.to_numpy(), bins=edges)
    act_counts, _ = np.histogram(act.to_numpy(), bins=edges)

    expected = ref_counts / ref_counts.sum() if ref_counts.sum() else np.ones_like(ref_counts) / len(ref_counts)
    actuals = act_counts / act_counts.sum() if act_counts.sum() else np.ones_like(act_counts) / len(act_counts)

    expected = expected.astype(float)
    actuals = actuals.astype(float)
    # Add 1e-4 to empty bins as specified.
    expected = np.where(expected == 0, EPS, expected)
    actuals = np.where(actuals == 0, EPS, actuals)
    # Renormalize after epsilon adjustment to keep shares summing ~1.
    expected = expected / expected.sum()
    actuals = actuals / actuals.sum()

    psi = float(np.sum((actuals - expected) * np.log(actuals / expected)))
    return {
        "psi": psi,
        "actual_bin_count": int(actual_bins),
        "edges": [float(x) for x in edges.tolist()],
        "expected_shares": [float(x) for x in expected.tolist()],
        "actual_shares": [float(x) for x in actuals.tolist()],
    }


def ks_numeric(reference: pd.Series, actual: pd.Series) -> dict[str, Any]:
    ref = _clean_numeric(reference)
    act = _clean_numeric(actual)
    if len(ref) == 0 or len(act) == 0:
        return {"ks_statistic": None, "ks_pvalue": None, "reference_n": int(len(ref)), "actual_n": int(len(act))}
    res = stats.ks_2samp(ref.to_numpy(), act.to_numpy(), method="auto")
    return {
        "ks_statistic": float(res.statistic),
        "ks_pvalue": float(res.pvalue),
        "reference_n": int(len(ref)),
        "actual_n": int(len(act)),
    }


def weather_category_series(series: pd.Series) -> pd.Series:
    s = series.copy()
    # Treat missing as its own category.
    missing_mask = s.isna() | s.astype(str).str.strip().eq("") | s.astype(str).str.lower().eq("nan")
    out = s.astype(str).str.strip().str.lower()
    out = out.where(~missing_mask, "missing")
    # normalize unexpected capitalization
    out = out.replace({"nan": "missing", "none": "missing"})
    return out


def psi_categorical(reference: pd.Series, actual: pd.Series, categories: list[str]) -> dict[str, Any]:
    ref = weather_category_series(reference)
    act = weather_category_series(actual)
    ref_counts = ref.value_counts()
    act_counts = act.value_counts()
    expected = np.array([float(ref_counts.get(cat, 0)) for cat in categories], dtype=float)
    actuals = np.array([float(act_counts.get(cat, 0)) for cat in categories], dtype=float)
    expected = expected / expected.sum() if expected.sum() else np.ones_like(expected) / len(expected)
    actuals = actuals / actuals.sum() if actuals.sum() else np.ones_like(actuals) / len(actuals)
    expected = np.where(expected == 0, EPS, expected)
    actuals = np.where(actuals == 0, EPS, actuals)
    expected = expected / expected.sum()
    actuals = actuals / actuals.sum()
    psi = float(np.sum((actuals - expected) * np.log(actuals / expected)))
    return {
        "psi": psi,
        "categories": categories,
        "expected_shares": {cat: float(v) for cat, v in zip(categories, expected)},
        "actual_shares": {cat: float(v) for cat, v in zip(categories, actuals)},
        "reference_counts": {cat: int(ref_counts.get(cat, 0)) for cat in categories},
        "actual_counts": {cat: int(act_counts.get(cat, 0)) for cat in categories},
    }


def make_shifted_test(test_df: pd.DataFrame, seed: int = SEED) -> tuple[pd.DataFrame, dict[str, Any]]:
    shifted = test_df.copy(deep=True)
    # 1) Increase distance_km by exactly 4 for every row with a non-missing value.
    dist = pd.to_numeric(shifted["distance_km"], errors="coerce")
    non_missing_mask = dist.notna()
    shifted.loc[non_missing_mask, "distance_km"] = dist.loc[non_missing_mask] + 4.0

    # 2) Relabel random rows of every other weather category, including missing, to heavy_rain
    # until heavy_rain is exactly 25% of all rows (rounded to nearest whole row).
    n = len(shifted)
    target_heavy = int(round(0.25 * n))  # nearest whole row
    weather_norm = weather_category_series(shifted["weather"])
    current_heavy = int((weather_norm == "heavy_rain").sum())
    needed = target_heavy - current_heavy
    info: dict[str, Any] = {
        "rows": n,
        "original_heavy_rain_count": current_heavy,
        "target_heavy_rain_count": target_heavy,
        "rows_to_relabel": needed,
        "seed": seed,
    }
    if needed < 0:
        raise ValueError(f"heavy_rain already above target: {current_heavy} > {target_heavy}")
    if needed > 0:
        eligible_idx = shifted.index[weather_norm != "heavy_rain"].to_numpy()
        rng = np.random.default_rng(seed)
        chosen = rng.choice(eligible_idx, size=needed, replace=False)
        # preserve missing category as actual NaN in original? No - we are relabelling to heavy_rain.
        shifted.loc[chosen, "weather"] = "heavy_rain"
    after = weather_category_series(shifted["weather"])
    info["final_heavy_rain_count"] = int((after == "heavy_rain").sum())
    info["final_heavy_rain_share"] = float(info["final_heavy_rain_count"] / n)
    info["eligible_non_heavy_before"] = int((weather_norm != "heavy_rain").sum())
    # verify no other categories were changed except selected ones
    changed = int((weather_category_series(test_df["weather"]) != weather_category_series(shifted["weather"])).sum())
    info["changed_weather_rows"] = changed
    return shifted, info


def compute_drift_report(
    train_csv: Path | str = DEFAULT_TRAIN_CSV,
    test_csv: Path | str = DEFAULT_TEST_CSV,
    *,
    seed: int = SEED,
) -> dict[str, Any]:
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)
    shifted, shift_info = make_shifted_test(test, seed=seed)

    report: dict[str, Any] = {
        "reference": str(train_csv),
        "comparison_original": str(test_csv),
        "comparison_shifted": "in_memory_shifted_copy_of_test",
        "seed": seed,
        "psi_thresholds": {"no_drift": "PSI < 0.1", "monitor": "0.1 <= PSI <= 0.2", "significant_drift": "PSI > 0.2"},
        "numeric_features": NUMERIC_FEATURES,
        "weather_categories": WEATHER_CATEGORIES,
        "missing_weather_counts": {
            "train_missing_weather": int(train["weather"].isna().sum()),
            "train_rows": int(len(train)),
            "test_missing_weather": int(test["weather"].isna().sum()),
            "test_rows": int(len(test)),
        },
        "shift_info": shift_info,
        "comparisons": {},
    }

    for name, comp_df in [("train_vs_test", test), ("train_vs_shifted_test", shifted)]:
        rows = []
        for feat in NUMERIC_FEATURES:
            ks = ks_numeric(train[feat], comp_df[feat])
            psi_res = psi_numeric(train[feat], comp_df[feat], n_bins=10)
            rows.append({
                "feature": feat,
                "type": "numeric",
                "model_feature": MODEL_FEATURE_STATUS.get(feat, "unknown"),
                **ks,
                "psi": psi_res["psi"],
                "drift_class": classify_psi(psi_res["psi"]),
                "actual_bin_count": psi_res["actual_bin_count"],
                "bin_edges": psi_res["edges"],
            })
        weather_psi = psi_categorical(train["weather"], comp_df["weather"], WEATHER_CATEGORIES)
        report["comparisons"][name] = {
            "numeric": rows,
            "weather": {
                "feature": "weather",
                "type": "categorical",
                "model_feature": MODEL_FEATURE_STATUS.get("weather", "unknown"),
                "psi": weather_psi["psi"],
                "drift_class": classify_psi(weather_psi["psi"]),
                "categories": weather_psi["categories"],
                "reference_counts": weather_psi["reference_counts"],
                "actual_counts": weather_psi["actual_counts"],
                "reference_shares": weather_psi["expected_shares"],
                "actual_shares": weather_psi["actual_shares"],
            },
        }
    return report


def format_report_text(report: dict[str, Any]) -> str:
    lines = []
    lines.append("DRIFT REPORT")
    lines.append(f"reference={report['reference']}")
    lines.append(f"comparison_original={report['comparison_original']}")
    lines.append(f"seed={report['seed']}")
    mw = report["missing_weather_counts"]
    lines.append(f"train_missing_weather={mw['train_missing_weather']}/{mw['train_rows']}")
    lines.append(f"test_missing_weather={mw['test_missing_weather']}/{mw['test_rows']}")
    si = report["shift_info"]
    lines.append(
        "shifted_heavy_rain original={original_heavy_rain_count} target={target_heavy_rain_count} relabelled={rows_to_relabel} final={final_heavy_rain_count} final_share={final_heavy_rain_share:.6f}".format(**si)
    )
    for name, comp in report["comparisons"].items():
        lines.append(f"== {name} ==")
        for row in comp["numeric"]:
            lines.append(
                f"{row['feature']}\tmodel_feature={row['model_feature']}\tks_stat={row['ks_statistic']:.6f}\tks_p={row['ks_pvalue']:.6g}\tpsi={row['psi']:.6f}\tbins={row['actual_bin_count']}\tclass={row['drift_class']}"
            )
        w = comp["weather"]
        lines.append(
            f"weather\tmodel_feature={w['model_feature']}\tpsi={w['psi']:.6f}\tclass={w['drift_class']}\tref_counts={w['reference_counts']}\tactual_counts={w['actual_counts']}"
        )
    return "\n".join(lines)


def main() -> int:
    report = compute_drift_report()
    print(format_report_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
