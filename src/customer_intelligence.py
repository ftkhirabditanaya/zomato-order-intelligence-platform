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


# ------------------------- Part C C2 profiling + PCA -------------------------
C2_SELECTED_K = 3  # independently selected in C1 from both WCSS elbow + Dunn
PCA_N_COMPONENTS = 4
PCA_DISPLAY_DIMENSIONS = 2
PCA_VARIANCE_TARGET = 0.95
PCA_VARIANCE_TOLERANCE = 1e-6
C2_PROFILE_METRICS = list(C1_FEATURES)
C2_REQUIRED_PROFILE_COLUMNS = ["segment_id", "size", *C1_FEATURES, "business_name", "action"]

# Human business naming for the verified deterministic K=3 cluster IDs on customers.csv.
# Names are not relabels: KMeans `segment_id` values are retained unchanged. Each name
# reflects observed relative cluster characteristics, not inferred customer causation.
C2_BUSINESS_NAMES: dict[int, str] = {
    0: "Late-night high-value customers",
    1: "Occasional low-value customers",
    2: "Promo-heavy frequent customers",
}
C2_ACTIONS: dict[int, str] = {
    0: "Test late-night bundles for higher-value baskets; measure conversion, retention, and late-night order share before adjusting discounts.",
    1: "Test a checkout value bundle with a spend threshold; measure basket value, order frequency, and retention at low promo cost.",
    2: "Test loyalty benefits instead of blanket discounts; measure retention per promo cost because promo share and order frequency are high.",
}

PCA_LIMITATIONS: tuple[str, str] = (
    "Retaining only PC1 and PC2 discards variation in PC3 and PC4, so points that appear close in two dimensions may differ in the full four-dimensional profile.",
    "Principal components are linear combinations of the four standardised inputs, not intrinsically interpretable business behaviours; component signs and orientations need not map directly to customer concepts.",
)


def n_components_for_95(cumulative_variance: Iterable[float]) -> int:
    """First component count reaching `PCA_VARIANCE_TARGET`; explicit invalid cases.

    `cumulative_variance` must be finite, nondecreasing, and reach 1 eventually;
    inputs are not mutated. Sum-to-1 validation is performed separately on actual PCA
    output in `run_c2_profiling`.
    """
    values = np.asarray(list(cumulative_variance), dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("cumulative_variance must be a nonempty one-dimensional sequence")
    if not np.isfinite(values).all():
        raise ValueError("cumulative_variance contains NaN or infinite values")
    if (values < 0).any() or (values > 1 + PCA_VARIANCE_TOLERANCE).any():
        raise ValueError("cumulative variance values must lie between 0 and 1")
    if (np.diff(values) < -PCA_VARIANCE_TOLERANCE).any():
        raise ValueError("cumulative_variance must be nondecreasing")
    reached = np.flatnonzero(values >= PCA_VARIANCE_TARGET)
    if reached.size == 0:
        raise ValueError("no component count reaches 95% explained variance")
    return int(reached[0] + 1)


def run_c2_profiling(customers: pd.DataFrame, *, n_clusters: int = C2_SELECTED_K) -> dict[str, Any]:
    """C2 K=3 profiles + full PCA on exactly C1's four standardized features.

    Reuses `run_c1_segmentation`, hence identical `prepare_c1_features`, KMeans
    `n_init=10`, `random_state=42`, defaults, scaling, KMeans labels and cluster centres.
    Original input + original unscaled feature values are not mutated. Original unscaled
    (not scaled) customer features produce segment size + mean profile statistics.
    No C3-C5 operations, artifacts, test transformations, plots, or test-set use.
    """
    if not isinstance(customers, pd.DataFrame):
        raise TypeError("customers must be a pandas DataFrame")
    if (
        isinstance(n_clusters, bool)
        or not isinstance(n_clusters, (int, np.integer))
        or int(n_clusters) != C2_SELECTED_K
    ):
        raise ValueError(f"n_clusters must equal C1 selected K={C2_SELECTED_K}")
    n_clusters = int(n_clusters)
    if len(customers) < n_clusters:
        raise ValueError("n_clusters cannot exceed customer count")

    customers_before = customers.copy(deep=True)
    customers_original = customers.copy(deep=True)

    # Reuse C1 preprocessing + deterministic KMeans; no reimplementation/scaling drift.
    c1 = run_c1_segmentation(customers_original, k_values=[n_clusters])
    original_unscaled = c1["original_unscaled"].copy(deep=True)
    X_scaled = np.asarray(c1["X_scaled"], dtype=float)
    kmeans: KMeans = c1["models"][n_clusters]
    cluster_labels = np.asarray(c1["labels"][n_clusters], dtype=int).ravel()
    if cluster_labels.shape != (len(customers),):
        raise AssertionError("cluster assignment shape mismatch")
    if kmeans.cluster_centers_.shape != (n_clusters, len(C1_FEATURES)):
        raise AssertionError("KMeans cluster centre shape mismatch")
    if kmeans.n_init != N_INIT or kmeans.random_state != RANDOM_STATE:
        raise AssertionError("KMeans C1 configuration changed")
    expected_clusters = set(range(n_clusters))
    if set(cluster_labels.tolist()) != expected_clusters:
        raise ValueError(
            f"KMeans cluster IDs {sorted(set(cluster_labels.tolist()))}; expected {sorted(expected_clusters)}"
        )

    # Original *unscaled* values + cluster IDs. `size` + `mean`, never sums.
    with_segments = original_unscaled.copy(deep=True)
    with_segments["segment_id"] = cluster_labels
    counts = with_segments.groupby("segment_id", sort=True).size().rename("size")
    means = with_segments.groupby("segment_id", sort=True)[list(C1_FEATURES)].mean()
    segment_ids = sorted(int(v) for v in counts.index.tolist())

    profile_rows: list[dict[str, object]] = []
    for segment_id in segment_ids:
        if segment_id not in C2_BUSINESS_NAMES or segment_id not in C2_ACTIONS:
            raise ValueError(f"no verified business name/action for segment_id={segment_id}")
        row: dict[str, object] = {
            "segment_id": segment_id,
            "size": int(counts.loc[segment_id]),
        }
        for feature in C1_FEATURES:
            row[feature] = float(means.loc[segment_id, feature])
        row["business_name"] = C2_BUSINESS_NAMES[segment_id]
        row["action"] = C2_ACTIONS[segment_id]
        profile_rows.append(row)
    segment_profile = pd.DataFrame(profile_rows, columns=C2_REQUIRED_PROFILE_COLUMNS).sort_values("segment_id").reset_index(drop=True)
    if len(segment_profile) != n_clusters:
        raise AssertionError("profile row count != selected K")
    if int(segment_profile["size"].sum()) != len(customers):
        raise AssertionError("segment sizes do not sum to customer count")

    # Full PCA on exactly same four StandardScaler outputs; no extra features.
    from sklearn.decomposition import PCA

    pca = PCA(n_components=PCA_N_COMPONENTS)
    pca_transformed = pca.fit_transform(X_scaled)  # check shape; not used as cluster-centre output
    if pca_transformed.shape != (len(customers), PCA_N_COMPONENTS):
        raise AssertionError(f"PCA transformed shape {pca_transformed.shape}")
    explained = np.asarray(pca.explained_variance_ratio_, dtype=float).ravel()
    if explained.shape != (PCA_N_COMPONENTS,):
        raise AssertionError(f"PCA explained_variance_ratio_ shape {explained.shape}")
    if not np.isfinite(explained).all():
        raise ValueError("PCA explained variance contains NaN/inf")
    if not abs(float(explained.sum()) - 1.0) <= PCA_VARIANCE_TOLERANCE:
        raise ValueError(f"PCA explained variance sum {explained.sum()} not 1 within {PCA_VARIANCE_TOLERANCE}")
    if pca.components_.shape != (PCA_N_COMPONENTS, len(C1_FEATURES)):
        raise AssertionError("PCA components shape mismatch")

    cumulative = np.cumsum(explained)
    component_names = [f"PC{i}" for i in range(1, PCA_N_COMPONENTS + 1)]
    pca_explained_variance = pd.DataFrame(
        {
            "component": component_names,
            "explained_variance_ratio": explained,
            "cumulative_explained_variance": cumulative,
        }
    )
    n_components_95 = n_components_for_95(cumulative)
    if not abs(float(cumulative[-1]) - 1.0) <= PCA_VARIANCE_TOLERANCE:
        raise ValueError("PCA cumulative variance does not end at 1")

    cluster_centres_2d = np.asarray(pca.transform(kmeans.cluster_centers_)[:, :PCA_DISPLAY_DIMENSIONS], dtype=float)
    if cluster_centres_2d.shape != (n_clusters, PCA_DISPLAY_DIMENSIONS):
        raise AssertionError("transformed cluster-centre shape mismatch")
    if not np.isfinite(cluster_centres_2d).all():
        raise ValueError("transformed cluster centres contain NaN/inf")
    cluster_centre_pca = pd.DataFrame(
        {
            "cluster": segment_ids,
            "PC1": cluster_centres_2d[:, 0],
            "PC2": cluster_centres_2d[:, 1],
        }
    ).sort_values("cluster").reset_index(drop=True)

    # Preserve original customer-to-cluster order + original customer IDs, if present.
    assignments = pd.DataFrame({"segment_id": cluster_labels})
    if "customer_id" in customers.columns:
        assignments.insert(0, "customer_id", customers["customer_id"].copy(deep=True).reset_index(drop=True).to_numpy())

    pd.testing.assert_frame_equal(customers, customers_before)
    return {
        "selected_K": n_clusters,
        "kmeans": kmeans,
        "original_unscaled": original_unscaled,
        "X_scaled": X_scaled,
        "cluster_assignments": assignments.reset_index(drop=True),
        "cluster_labels": cluster_labels,
        "segment_profile": segment_profile,
        "pca": pca,
        "pca_explained_variance": pca_explained_variance,
        "cumulative_explained_variance": cumulative,
        "n_components_for_95%": n_components_95,
        "cluster_centre_pca": cluster_centre_pca,
        "pca_limitations": list(PCA_LIMITATIONS),
    }
