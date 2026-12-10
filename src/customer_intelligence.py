"""Part C C1 customer segmentation: standardised K-Means + exact Dunn index.

Only C1 is implemented. Original unscaled customer data is preserved separately for
possible later profiling; this module does not profile, save artifacts, or touch Part A/B.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

C1_FEATURES: tuple[str, str, str, str] = (
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
)
C1_EXCLUDED_COLUMNS = ("customer_id", "city")
DEFAULT_K_VALUES: tuple[int, int, int, int, int, int] = (2, 3, 4, 5, 6, 7)
RANDOM_STATE = 42
N_INIT = 10
RESULT_COLUMNS = ["K", "WCSS", "Dunn"]


class DunnIndexUndefined(ValueError):
    """Raised when the exact Dunn denominator/numerator sets are undefined or denominator is zero."""


def prepare_c1_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """Return unscaled copy, standardised values, fitted scaler; never mutate `df`.

    Exactly `C1_FEATURES` are selected. IDs, city, and unrelated columns cannot enter
    clustering. Values are checked numeric + finite before scaling.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    missing = [c for c in C1_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"missing required C1 features: {missing}")
    if df.empty:
        raise ValueError("customers dataframe is empty")

    original_unscaled = df.loc[:, list(C1_FEATURES)].copy(deep=True)
    try:
        numeric_original = original_unscaled.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("C1 features must be numeric") from exc
    if not np.isfinite(numeric_original.to_numpy(dtype=float)).all():
        raise ValueError("C1 features contain missing/non-finite values")

    scaler = StandardScaler()
    X_scaled = np.asarray(scaler.fit_transform(numeric_original), dtype=float)
    if X_scaled.shape != (len(df), len(C1_FEATURES)):
        raise AssertionError(f"unexpected standardised shape {X_scaled.shape}")
    if not np.isfinite(X_scaled).all():
        raise ValueError("standardisation produced non-finite values")
    return original_unscaled, X_scaled, scaler


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Exact Dunn index from **all actual pairwise Euclidean distances**.

    `Dunn = min_{i,j in different clusters} distance(x_i,x_j)
           / max_{i,j in same cluster,i<j} distance(x_i,x_j)`.

    Singleton clusters contribute no intra-cluster pair but *do* contribute all
    inter-cluster pairs; they are not discarded. No sampling or centroids.
    Undefined cases raise `DunnIndexUndefined`, never inf/nan/substituted metric:

    * fewer than two clusters;
    * no inter-cluster pairs;
    * no intra-cluster pairs (including all-singleton clustering); or
    * `max_intra_distance == 0` (the required denominator is zero).

    A zero numerator (`min_inter_distance == 0`) is valid when max intra > 0.
    Inputs are not mutated.
    """
    X_array = np.asarray(X, dtype=float)
    if X_array.ndim != 2:
        raise ValueError("X must be a 2D array")
    if X_array.shape[1] == 0 or len(X_array) < 2:
        raise ValueError("Dunn requires at least two samples and one feature")
    if not np.isfinite(X_array).all():
        raise ValueError("X contains NaN or infinite values")
    X_original = X_array.copy()

    labels_array = np.asarray(labels)
    if labels_array.ndim != 1 or len(labels_array) != len(X_array):
        raise ValueError("labels must be 1D with len(labels) == len(X)")
    if pd.isna(labels_array).any():
        raise ValueError("labels contain missing values")
    labels_original = labels_array.copy()

    # Number of unique clusters without relying on numeric ordering.
    unique_clusters = pd.unique(labels_array)
    if len(unique_clusters) < 2:
        raise DunnIndexUndefined("Dunn undefined: fewer than two clusters")

    left, right = np.triu_indices(len(X_array), k=1)
    delta = X_array[left] - X_array[right]
    pairwise_distances = np.linalg.norm(delta, axis=1)
    same_cluster = labels_array[left] == labels_array[right]

    intra_distances = pairwise_distances[same_cluster]
    inter_distances = pairwise_distances[~same_cluster]

    if inter_distances.size == 0:
        raise DunnIndexUndefined("Dunn undefined: no inter-cluster point pairs")
    if intra_distances.size == 0:
        raise DunnIndexUndefined("Dunn undefined: no intra-cluster point pairs")

    min_inter_distance = float(np.min(inter_distances))
    max_intra_distance = float(np.max(intra_distances))
    if not np.isfinite(min_inter_distance) or not np.isfinite(max_intra_distance):
        raise DunnIndexUndefined("Dunn undefined: non-finite pairwise distance")
    if max_intra_distance == 0.0:
        raise DunnIndexUndefined("Dunn undefined: maximum intra-cluster pairwise distance is zero")
    # Catch accidental input mutation; no output transformation relies on it.
    np.testing.assert_array_equal(X_array, X_original)
    np.testing.assert_array_equal(labels_array, labels_original)
    value = min_inter_distance / max_intra_distance
    if not np.isfinite(value):
        raise DunnIndexUndefined("Dunn undefined: non-finite result")
    return float(value)


def kmeans_comparison(
    X_scaled: np.ndarray,
    k_values: Iterable[int] = DEFAULT_K_VALUES,
) -> tuple[pd.DataFrame, dict[int, KMeans], dict[int, np.ndarray]]:
    """Fit one fresh KMeans per K and return six-row-style table + fitted models + labels.

    Only `n_clusters`, `n_init=10`, `random_state=42` are set; all other KMeans
    parameters remain scikit-learn defaults. K=2..7 by default. No test set.
    """
    X = np.asarray(X_scaled, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(C1_FEATURES):
        raise ValueError(f"X_scaled must have shape (n, {len(C1_FEATURES)}); got {X.shape}")
    if len(X) < 2 or not np.isfinite(X).all():
        raise ValueError("X_scaled must be finite and nonempty")
    X_before = X.copy()

    ks = list(k_values)
    if not ks or any(isinstance(k, bool) or int(k) != k or int(k) < 1 for k in ks):
        raise ValueError("k_values must contain positive integers")
    ks = [int(k) for k in ks]
    if len(set(ks)) != len(ks):
        raise ValueError("k_values must not contain duplicates")
    if any(k > len(X) for k in ks):
        raise ValueError("n_clusters cannot exceed n_samples")

    rows: list[dict[str, float | int]] = []
    models: dict[int, KMeans] = {}
    labels_by_k: dict[int, np.ndarray] = {}
    for k in ks:
        model = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE)
        cluster_labels = np.asarray(model.fit_predict(X), dtype=int).ravel()
        if cluster_labels.shape != (len(X),):
            raise AssertionError(f"K={k}: unexpected label shape {cluster_labels.shape}")
        if model.cluster_centers_.shape != (k, X.shape[1]):
            raise AssertionError(f"K={k}: unexpected centre shape {model.cluster_centers_.shape}")
        wcss = float(model.inertia_)
        dunn = dunn_index(X, cluster_labels)
        if not np.isfinite(wcss) or wcss < 0.0:
            raise ValueError(f"K={k}: invalid WCSS {wcss}")
        if not np.isfinite(dunn):
            raise ValueError(f"K={k}: invalid Dunn {dunn}")
        rows.append({"K": k, "WCSS": wcss, "Dunn": dunn})
        models[k] = model
        labels_by_k[k] = cluster_labels

    np.testing.assert_array_equal(X, X_before)
    result = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    return result, models, labels_by_k


def run_c1_segmentation(customers: pd.DataFrame, k_values: Iterable[int] = DEFAULT_K_VALUES) -> dict[str, Any]:
    """C1 pipeline. `customers` input not mutated; original unscaled features retained."""
    customers_before = customers.copy(deep=True)
    original_unscaled, X_scaled, scaler = prepare_c1_features(customers)
    results, models, labels = kmeans_comparison(X_scaled, k_values=k_values)
    pd.testing.assert_frame_equal(customers, customers_before)
    return {
        "original_unscaled": original_unscaled,
        "X_scaled": X_scaled,
        "scaler": scaler,
        "results": results,
        "models": models,
        "labels": labels,
    }
