"""Data cleaning for the Zomato Order Intelligence Platform.

Part A Task 2 requires clean_orders(df) to apply four cleaning steps in this
exact order and log row/missing counts after every step. This module performs
no modelling and does not mutate the caller's DataFrame.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "reports" / "partA_data_audit.md"

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISSING_COUNT_COLUMNS = ["distance_km", "prep_time_min", "rider_load", "weather"]
ORDER_TS_MIN = pd.Timestamp("2026-01-01 00:00")
ORDER_TS_MAX = pd.Timestamp("2026-04-30 23:59")

CLEANING_STEP_NAMES = [
    "raw input (before cleaning)",
    "1 remove exact duplicate rows keeping first",
    "2 standardise strings + weather NA -> missing",
    "3 correct types + explicit order_ts parsing",
    "4 remove impossible values",
]

YEAR_FIRST_TS = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$"
DAY_FIRST_TS = r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$"


def _missing_cell_count(df: pd.DataFrame) -> int:
    """Total missing cells across distance_km, prep_time_min, rider_load, weather."""
    present = [c for c in MISSING_COUNT_COLUMNS if c in df.columns]
    if not present:
        return 0
    return int(df[present].isna().sum().sum())


def _strip_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace in every string-valued cell."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_string_dtype(out[col]) or out[col].dtype == object:
            out[col] = out[col].map(lambda x: x.strip() if isinstance(x, str) else x)
    return out


def _parse_order_ts(series: pd.Series) -> pd.Series:
    """Parse year-first and day-first timestamps with separate explicit formats.

    Never use format='mixed' or dayfirst=True on the whole column. PDF Part A
    Task 2(c) requires each of the two formats to be parsed with its own format.
    """
    original_index = series.index
    raw = series.map(lambda x: x.strip() if isinstance(x, str) else x)
    as_text = raw.astype("string")

    year_first = as_text.str.match(YEAR_FIRST_TS).fillna(False)
    day_first = as_text.str.match(DAY_FIRST_TS).fillna(False)

    unmatched = ~(year_first | day_first)
    if bool(unmatched.any()):
        bad = as_text.loc[unmatched].head(5).tolist()
        raise ValueError(f"order_ts values match neither explicit format: {bad}")

    parsed = pd.Series(pd.NaT, index=original_index, dtype="datetime64[ns]")
    if bool(year_first.any()):
        parsed.loc[year_first] = pd.to_datetime(
            as_text.loc[year_first], format="%Y-%m-%d %H:%M", errors="raise"
        ).to_numpy()
    if bool(day_first.any()):
        parsed.loc[day_first] = pd.to_datetime(
            as_text.loc[day_first], format="%d/%m/%Y %H:%M", errors="raise"
        ).to_numpy()

    return parsed


def _parse_order_value_inr(series: pd.Series) -> pd.Series:
    """Convert numeric or text basket values such as 'INR 1,240' to float."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="raise").astype(float)

    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(r"(?i)\bINR\b", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def _numeric(series: pd.Series, name: str) -> pd.Series:
    """Convert a column to numeric without silently coercing bad values to NaN."""
    try:
        return pd.to_numeric(series, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Could not convert {name} to numeric") from exc


def assert_clean_orders(df: pd.DataFrame) -> None:
    """Plain assertion checks required by Part A Task 3; fail loudly."""
    assert not df.duplicated().any(), "Duplicate rows remain after cleaning"
    assert set(df["city"].dropna().unique()).issubset(set(CITIES)), "Unknown city remains"
    assert set(df["city"].unique()) == set(CITIES), f"Expected exactly {CITIES}"
    assert len(set(df["city"].unique())) == 5, "city must have exactly five values"
    assert df["items"].notna().all(), "items missing after cleaning"
    assert df["items"].ge(1).all(), "items must be at least 1"
    assert (df["distance_km"].isna() | df["distance_km"].gt(0)).all(), (
        "distance_km must be positive wherever present"
    )
    assert not df["distance_km"].lt(0).any(), "negative distance remains"
    assert df["order_ts"].notna().all(), "order_ts has unparsed missing values"
    assert df["order_ts"].ge(ORDER_TS_MIN).all(), "order_ts before 2026-01-01 00:00"
    assert df["order_ts"].le(ORDER_TS_MAX).all(), "order_ts after 2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr missing after cleaning"


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Apply Part A cleaning steps 1–4 in order and return a cleaned copy.

    Expected raw loading call:
        pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])

    Cleaning order:
      1. remove exact duplicate rows, keep first;
      2. strip strings, canonicalise city, Bangalore->Bengaluru, weather NA->missing;
      3. correct types, order_value_inr text->float, explicit two-format order_ts parsing;
      4. remove items==0 and negative distance_km; leave other missing values in place;
         do not alter order_value_inr or items; extreme baskets stay intact.

    Writes a Markdown cleaning log table to reports/partA_data_audit.md and runs
    assert_clean_orders(df) after cleaning. Does not mutate `df`.
    """
    log_rows: List[Dict[str, object]] = []

    def snapshot(step_index: int, frame: pd.DataFrame) -> None:
        log_rows.append(
            {
                "cleaning_step": CLEANING_STEP_NAMES[step_index],
                "row_count": int(len(frame)),
                "missing_cells": _missing_cell_count(frame),
            }
        )

    original = df.copy(deep=True)
    snapshot(0, original)

    # Cleaning step 1: exact duplicate rows, keeping first occurrence.
    step1 = original.drop_duplicates(keep="first").reset_index(drop=True)
    snapshot(1, step1)

    # Cleaning step 2: standardise strings + missing weather + canonical city.
    step2 = _strip_string_columns(step1)
    if "city" in step2.columns:
        step2["city"] = (
            step2["city"]
            .astype("string")
            .str.strip()
            .str.title()
            .replace({"Bangalore": "Bengaluru"})
        )
    if "weather" in step2.columns:
        weather = step2["weather"].astype("string").str.strip()
        step2["weather"] = weather.mask(
            weather.isna() | weather.eq("NA") | weather.str.lower().eq("na") | weather.eq(""),
            pd.NA,
        )
    snapshot(2, step2)

    # Cleaning step 3: correct types. Do not remove impossible values yet.
    step3 = step2.copy(deep=True)
    if "order_value_inr" in step3.columns:
        step3["order_value_inr"] = _parse_order_value_inr(step3["order_value_inr"])
    if "order_ts" in step3.columns:
        step3["order_ts"] = _parse_order_ts(step3["order_ts"])
    if "items" in step3.columns:
        items_numeric = _numeric(step3["items"], "items")
        if items_numeric.isna().any():
            raise ValueError("items contains missing/non-numeric values")
        if not (items_numeric % 1 == 0).all():
            raise ValueError("items must contain integer counts")
        step3["items"] = items_numeric.astype(int)
    for col in ["distance_km", "prep_time_min", "rider_load"]:
        if col in step3.columns:
            step3[col] = _numeric(step3[col], col)
    for col in ["order_id", "customer_id", "restaurant_id"]:
        if col in step3.columns:
            step3[col] = _numeric(step3[col], col).astype(int)
    for col in ["promo_used", "cancelled", "refund_issued"]:
        if col in step3.columns:
            step3[col] = _numeric(step3[col], col).astype(int)
    if "delivery_time_min" in step3.columns:
        step3["delivery_time_min"] = _numeric(step3["delivery_time_min"], "delivery_time_min").astype(float)
    snapshot(3, step3)

    # Cleaning step 4: remove impossible rows. Do not remove missing distances.
    keep = pd.Series(True, index=step3.index)
    keep &= step3["items"].ne(0)
    keep &= step3["distance_km"].isna() | step3["distance_km"].ge(0)
    step4 = step3.loc[keep].reset_index(drop=True)
    snapshot(4, step4)

    assert_clean_orders(step4)
    assert step4["distance_km"].isna().sum() + step4["distance_km"].gt(0).sum() == len(step4)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Part A Data Audit",
        "",
        "## Cleaning-step log",
        "",
        "Missing cells = total missing values across `distance_km`, `prep_time_min`, `rider_load`, and `weather`.",
        "Raw orders are loaded with `pd.read_csv(..., keep_default_na=False, na_values=[\"\"])`.",
        "",
        "| cleaning_step | row_count | missing_cells |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| {row['cleaning_step']} | {row['row_count']} | {row['missing_cells']} |"
        for row in log_rows
    )
    lines.extend(["", f"Cleaned row count: **{len(step4)}**", ""])
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"cleaned row count: {len(step4)}")
    return step4


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add order-value IQR outlier flag; fences learned from training only.

    Q1/Q3 use order_value_inr on `train`. Flag order_value_inr < Q1-1.5*IQR
    or > Q3+1.5*IQR. Keep flagged rows; do not remove or cap.
    """
    train_out = train.copy(deep=True)
    test_out = test.copy(deep=True)
    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    for frame in (train_out, test_out):
        frame["is_value_outlier"] = (
            (frame["order_value_inr"] < lower) | (frame["order_value_inr"] > upper)
        ).astype(int)
    print(
        "outlier fences train-only:",
        {"q1": q1, "q3": q3, "iqr": iqr, "lower": lower, "upper": upper},
    )
    print(
        "is_value_outlier counts:",
        {"train": int(train_out["is_value_outlier"].sum()), "test": int(test_out["is_value_outlier"].sum())},
    )
    return train_out, test_out


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Impute numeric medians + weather mode learned from training only.

    Returns train/test copies with zero missing values. Does not remove rows.
    `order_ts`, strings other than weather, IDs are not imputed because they are
    not missing in this dataset; numeric NaNs are filled with train medians.
    """
    train_out = train.copy(deep=True)
    test_out = test.copy(deep=True)
    numeric_cols = [c for c in train_out.columns if pd.api.types.is_numeric_dtype(train_out[c])]
    medians = train_out[numeric_cols].median(numeric_only=True)
    train_out[numeric_cols] = train_out[numeric_cols].fillna(medians)
    present_test_numeric = [c for c in numeric_cols if c in test_out.columns]
    test_out[present_test_numeric] = test_out[present_test_numeric].fillna(medians.loc[present_test_numeric])

    weather_mode = train_out["weather"].dropna().mode()
    if weather_mode.empty:
        raise ValueError("Cannot impute weather: training weather has no observed mode")
    weather_fill = str(weather_mode.iloc[0])
    train_out["weather"] = train_out["weather"].fillna(weather_fill)
    test_out["weather"] = test_out["weather"].fillna(weather_fill)

    assert not train_out.isna().any().any(), "Missing values remain in imputed training set"
    assert not test_out.isna().any().any(), "Missing values remain in imputed test set"
    print("weather mode train-only:", weather_fill)
    print("numeric medians train-only:", medians.to_dict())
    return train_out, test_out


def cleaning_step_log() -> pd.DataFrame:
    """Return a DataFrame view of the last generated cleaning-step table, if present."""
    if not REPORT_PATH.exists():
        return pd.DataFrame(columns=["cleaning_step", "row_count", "missing_cells"])
    text = REPORT_PATH.read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        if line.startswith("| ") and not line.startswith("| cleaning_step") and not line.startswith("|---"):
            parts = [p.strip() for p in line.strip("|").split("|")]
            if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                rows.append({"cleaning_step": parts[0], "row_count": int(parts[1]), "missing_cells": int(parts[2])})
    return pd.DataFrame(rows)
