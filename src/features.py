"""Feature engineering for Part B Stage 1 ETA regression.

Milestone 1 only: no estimator is trained here. `build_features` is a pure,
row-preserving transformer suitable as scikit-learn FunctionTransformer first
step. It joins restaurant attributes and adds order-time-safe features without
using target/outcome information. `freq_counts` is supplied externally, learned
once from complete Part A training set, embedded later in saved pipeline; never
recomputed from validation/test/incoming data.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESTAURANTS_PATH = PROJECT_ROOT / "data" / "restaurants.csv"

# Required prohibited predictive columns. `order_ts` raw is replaced by hour features.
LEAKAGE_COLUMNS = ("order_id", "cancelled", "refund_issued", "delivery_time_min")
REMOVED_COLUMNS = LEAKAGE_COLUMNS + ("order_ts",)

# Documented non-feature columns; not silently removed in output.
EXCLUDED_FROM_MODEL = (
    "order_id",
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "order_ts",
    "customer_id",  # identifier; no silent target/identity memorisation
    "is_value_outlier",  # Part A diagnostic; not raw orders.csv column; exclude model
)
ORDER_TS_FORMATS = (
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%d/%m/%Y %H:%M",
)

DISTANCE_BINS = [-np.inf, 3.0, 7.0, np.inf]
DISTANCE_BIN_LABELS = ["short", "medium", "long"]
DISTANCE_MISSING_LABEL = "missing"
RAIN_WEATHER = "rain"


def _numeric_text(series: pd.Series) -> pd.Series:
    """Numeric conversion; invalid/missing become NaN for downstream imputation, never stats."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    text = series.astype("string").str.strip()
    text = (
        text.str.replace(r"(?i)\bINR\b", "", regex=True)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(text, errors="coerce").astype(float)


def _clean_category(series: pd.Series) -> pd.Series:
    """Trim categorical strings; preserve missing as np.nan for scikit-learn."""
    out = series.astype("string").str.strip()
    out = out.replace({"": pd.NA, "NA": pd.NA, "na": pd.NA, "<NA>": pd.NA})
    return out.astype(object).where(out.notna(), np.nan)


def _normalise_restaurant_id(series: pd.Series) -> pd.Series:
    """Normalise integer-like restaurant IDs; missing/unknown remain NaN for safe left join."""
    numeric = pd.to_numeric(series.astype("string").str.strip(), errors="coerce").astype(float)
    return numeric.replace([np.inf, -np.inf], np.nan)


def _parse_order_ts(series: pd.Series) -> pd.Series:
    """Parse known order_ts formats; raise on missing/unparsed timestamps. Does not infer missing hour."""
    if pd.api.types.is_datetime64_any_dtype(series):
        parsed = series.astype("datetime64[ns]")
        if parsed.isna().any():
            raise ValueError("order_ts contains missing/unparsed timestamps")
        return parsed

    original_index = series.index
    text = series.astype("string").str.strip()
    parsed = pd.Series(pd.NaT, index=original_index, dtype="datetime64[ns]")

    # Masks are explicit; no format='mixed' / dayfirst swapping. Part A train saved ISO-like text.
    day_first = r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$"

    # Build masks per exact format to avoid ambiguous parsing.
    day_first_mask = text.str.match(day_first).fillna(False)
    minute_space = text.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$").fillna(False)
    second_space = text.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$").fillna(False)
    minute_iso_t = text.str.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$").fillna(False)
    second_iso_t = text.str.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$").fillna(False)

    groups = [
        (minute_space, "%Y-%m-%d %H:%M", None),
        (second_space, "%Y-%m-%d %H:%M:%S", None),
        (minute_iso_t, "%Y-%m-%dT%H:%M", None),
        (second_iso_t, "%Y-%m-%dT%H:%M:%S", None),
        (day_first_mask, "%d/%m/%Y %H:%M", None),
    ]

    covered = pd.Series(False, index=original_index)
    for mask, fmt, _ in groups:
        if bool(mask.any()):
            parsed.loc[mask] = pd.to_datetime(text.loc[mask], format=fmt, errors="raise").to_numpy()
            covered.loc[mask] = True

    if not bool(covered.all()):
        bad = text.loc[~covered].head(5).tolist()
        raise ValueError(f"order_ts missing/unparsed; no silent hour fallback: {bad}")
    return parsed


def build_features(df: pd.DataFrame, freq_counts: Mapping[int, int] | Dict[int, int]) -> pd.DataFrame:
    """Return preserved rows + restaurant join + order-time-safe ETA features.

    `freq_counts` is `train["restaurant_id"].value_counts().to_dict()` from complete
    Part A training set only. Unknown restaurant IDs get restaurant_frequency=0;
    unmatched restaurant attributes remain NaN for later pipeline imputation; no
    rows are dropped. Input is not mutated. No target/outcome used.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("build_features expects a pandas DataFrame")
    if "restaurant_id" not in df.columns:
        raise ValueError("restaurant_id column is required")
    if "order_ts" not in df.columns:
        raise ValueError("order_ts column is required")

    original_index = df.index.copy()
    original_len = len(df)
    out = df.copy(deep=True)

    # Numeric order-time fields; invalid -> NaN, never silently filled with learned stats.
    out["order_value_inr"] = _numeric_text(out["order_value_inr"]) if "order_value_inr" in out.columns else np.nan
    for col in ("items", "distance_km", "prep_time_min", "rider_load", "promo_used", "customer_id"):
        if col in out.columns:
            out[col] = _numeric_text(out[col])
    if "weather" in out.columns:
        out["weather"] = _clean_category(out["weather"]).str.lower()
    if "city" in out.columns:
        out["city"] = _clean_category(out["city"]).str.title().replace({"Bangalore": "Bengaluru"})
    if "payment_mode" in out.columns:
        out["payment_mode"] = _clean_category(out["payment_mode"]).str.lower()

    # Restaurant information: safe left join on normalised ID; no row multiplication.
    original_restaurant_id = out["restaurant_id"].copy(deep=True)
    out["_restaurant_id_key"] = _normalise_restaurant_id(out["restaurant_id"])
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    restaurants = restaurants.rename(columns={"restaurant_id": "_restaurant_id_restaurant"})
    restaurants["_restaurant_id_restaurant"] = _normalise_restaurant_id(restaurants["_restaurant_id_restaurant"])
    restaurants = restaurants.dropna(subset=["_restaurant_id_restaurant"]).drop_duplicates("_restaurant_id_restaurant")
    if "cuisine" in restaurants.columns:
        restaurants["cuisine"] = _clean_category(restaurants["cuisine"]).str.title()

    restaurant_attributes = [
        c for c in restaurants.columns if c != "_restaurant_id_restaurant" and c not in out.columns
    ]
    rest = restaurants[["_restaurant_id_restaurant"] + restaurant_attributes]
    merged = out.merge(rest, how="left", left_on="_restaurant_id_key", right_on="_restaurant_id_restaurant", sort=False)
    assert len(merged) == original_len, "restaurant join changed row count"
    merged = merged.drop(columns=["_restaurant_id_key", "_restaurant_id_restaurant"], errors="ignore")
    merged["restaurant_id"] = original_restaurant_id.to_numpy()
    merged.index = original_index

    # External restaurant-frequency encoding; no recomputation from this DataFrame.
    restaurant_keys = _normalise_restaurant_id(merged["restaurant_id"])
    normalised_freq_counts: dict[float, float] = {}
    for key, value in freq_counts.items():
        normalised_key = _normalise_restaurant_id(pd.Series([key])).iloc[0]
        if pd.isna(normalised_key):
            continue
        try:
            normalised_freq_counts[float(normalised_key)] = float(value) if not pd.isna(value) else 0.0
        except (TypeError, ValueError):
            normalised_freq_counts[float(normalised_key)] = 0.0
    merged["restaurant_frequency"] = restaurant_keys.map(normalised_freq_counts).fillna(0.0).astype(float)

    # Order-time features.
    order_ts = _parse_order_ts(merged["order_ts"])
    hour = order_ts.dt.hour.astype(int)
    merged["hour"] = hour
    merged["is_peak_hour"] = (hour.ge(19) & hour.le(21)).astype(int)
    angle = 2.0 * np.pi * hour.to_numpy(dtype=float) / 24.0
    merged["hour_sin"] = np.sin(angle)
    merged["hour_cos"] = np.cos(angle)

    distance = merged["distance_km"] if "distance_km" in merged.columns else pd.Series(np.nan, index=merged.index)
    distance = pd.to_numeric(distance, errors="coerce").astype(float)
    weather = merged["weather"] if "weather" in merged.columns else pd.Series(pd.NA, index=merged.index)
    rain_indicator = weather.astype("string").str.strip().str.lower().eq(RAIN_WEATHER).fillna(False).astype(int)
    merged["distance_rain_interaction"] = distance * rain_indicator  # NaN distance remains NaN; no silent zero
    merged["distance_missing"] = distance.isna().astype(int)

    binned = pd.cut(distance, bins=DISTANCE_BINS, labels=DISTANCE_BIN_LABELS, include_lowest=True, right=True).astype(object)
    binned.loc[distance.isna()] = DISTANCE_MISSING_LABEL
    merged["distance_bin"] = binned.fillna(DISTANCE_MISSING_LABEL)

    # Required prohibited leakage columns are not predictive features.
    merged = merged.drop(columns=[c for c in REMOVED_COLUMNS if c in merged.columns], errors="ignore")
    assert len(merged) == original_len, "feature engineering changed row count"
    merged.index = original_index
    return merged


# ------------------------- Milestone 2 reusable preprocessing -------------------------
ETA_TARGET = "delivery_time_min"
ETA_VALIDATION_RANDOM_STATE = 42


def split_xy(df: pd.DataFrame, target: str = ETA_TARGET) -> tuple[pd.DataFrame, pd.Series]:
    """Return raw X + numeric target; never leak target/outcome/identifier columns."""
    if target not in df.columns:
        raise ValueError(f"target column {target!r} is required")
    drop = set(LEAKAGE_COLUMNS) | set(EXCLUDED_FROM_MODEL) | {target, "order_id", "cancelled", "refund_issued"}
    # order_ts is not a final feature, but raw order_ts is required input for build_features hour derivation.
    X = df.drop(columns=[c for c in drop if c in df.columns and c != "order_ts"], errors="ignore").copy()
    y = pd.to_numeric(df[target], errors="raise").astype(float)
    assert not X.columns.intersection(drop - {"order_ts"}).any(), "leakage/target column remained in X"
    return X, y


def make_eta_validation_split(train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Define ETA validation split once: 80/20 random seed42 no stratification; test untouched."""
    if ETA_TARGET not in train.columns:
        raise ValueError("delivery_time_min target required")
    return train_test_split(train, test_size=0.2, train_size=0.8, random_state=ETA_VALIDATION_RANDOM_STATE, shuffle=True)


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    *,
    drop_first: bool = True,
    sparse_output: bool = True,
) -> ColumnTransformer:
    """Reusable ColumnTransformer; fitted only inside pipeline on training partition.

    Numeric: median imputation + StandardScaler. Categorical: most-frequent + OHE
    unknown ignore; linear drop='first', tree drop=None. No test stats.
    """
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first" if drop_first else None, handle_unknown="ignore", sparse_output=sparse_output)),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", numeric_pipe, numeric_features), ("categorical", categorical_pipe, categorical_features)],
        remainder="drop",
        sparse_threshold=0.3 if sparse_output else 0.0,
    )


def infer_feature_types(df_raw: pd.DataFrame, freq_counts: Mapping[int, int] | Dict[int, int]) -> tuple[list[str], list[str]]:
    """Infer numeric/categorical output after `build_features`, no target; no silent drop.

    Raw `restaurant_id` is join/freq key, not continuous predictor. `distance_missing`
    output remains for diagnostics, but model inference excludes it because
    `distance_bin='missing'` already encodes missingness; avoids exact linear dependence.
    """
    X, _ = split_xy(df_raw.assign(delivery_time_min=df_raw.get("delivery_time_min", 0.0)))
    engineered = build_features(X, freq_counts)
    excluded_model_features = {"restaurant_id", "distance_missing"}
    numeric = [
        c
        for c in engineered.columns
        if pd.api.types.is_numeric_dtype(engineered[c]) and c not in excluded_model_features
    ]
    categorical = [c for c in engineered.columns if c not in numeric and c not in excluded_model_features]
    return numeric, categorical


def make_eta_pipeline(
    model: object,
    freq_counts: Mapping[int, int] | Dict[int, int],
    numeric_features: list[str],
    categorical_features: list[str],
    *,
    drop_first: bool = True,
    sparse_output: bool = True,
) -> Pipeline:
    """Full raw-row pipeline: build_features FIRST + ColumnTransformer + estimator."""
    feature_engineering = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
    preprocessor = build_preprocessor(numeric_features, categorical_features, drop_first=drop_first, sparse_output=sparse_output)
    return Pipeline([("features", feature_engineering), ("preprocessor", preprocessor), ("model", model)])
