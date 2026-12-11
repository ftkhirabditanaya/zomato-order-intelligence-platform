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


# ------------------------- Part C C3 anomaly detection -------------------------
C3_ANOMALY_FEATURES: tuple[str, str, str, str, str] = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
)
C3_REQUIRED_COLUMNS: tuple[str, ...] = ("order_id", *C3_ANOMALY_FEATURES)
C3_METHOD_NAMES: tuple[str, str, str] = ("Z-score", "IQR", "Isolation Forest")
C3_COMPARISON_COLUMNS = ["method", "flagged", "TP", "precision", "recall", "F1"]
C3_ZSCORE_THRESHOLD = 3.0
C3_IQR_MULTIPLIER = 1.5
C3_CONTAMINATION = 0.01
C3_QUANTILE_INTERPOLATION = "linear"
C3_MARKER = "# ------------------------- Part C C3 anomaly detection -------------------------"


def score_binary_anomalies(y_true: np.ndarray, flagged: np.ndarray) -> dict[str, int | float]:
    """Exact counts + precision/recall/F1; zero denominators return zero; no mutation."""
    truth_original = np.asarray(y_true)
    flags_original = np.asarray(flagged)
    if truth_original.ndim != 1 or flags_original.ndim != 1 or len(truth_original) != len(flags_original):
        raise ValueError("y_true + flagged must be aligned one-dimensional arrays")
    if truth_original.dtype == object or flags_original.dtype == object:
        raise ValueError("truth + flags must not contain missing/object values")
    if len(truth_original):
        if truth_original.dtype != bool and not np.isin(truth_original, [0, 1]).all():
            raise ValueError("y_true values must be boolean or 0/1")
        if flags_original.dtype != bool and not np.isin(flags_original, [0, 1]).all():
            raise ValueError("flagged values must be boolean or 0/1")
    truth = np.asarray(truth_original, dtype=bool); flags = np.asarray(flags_original, dtype=bool)
    truth_before = truth_original.copy(); flags_before = flags_original.copy()

    TP = int((truth & flags).sum())
    FP = int((~truth & flags).sum())
    FN = int((truth & ~flags).sum())
    TN = int((~truth & ~flags).sum())
    flagged_count = int(flags.sum())
    truth_positive = int(truth.sum())
    precision = float(TP / flagged_count) if flagged_count else 0.0
    recall = float(TP / truth_positive) if truth_positive else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    np.testing.assert_array_equal(truth_original, truth_before)
    np.testing.assert_array_equal(flags_original, flags_before)
    return {"flagged": flagged_count, "TP": TP, "FP": FP, "FN": FN, "TN": TN, "truth_positive": truth_positive, "precision": precision, "recall": recall, "F1": f1}


def zscore_values(values: pd.Series | np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return `(x-mean)/std(ddof=0)`, mean, population std; reject zero denominator."""
    original = pd.Series(values).astype(float).copy(deep=True)
    numeric = original.to_numpy(dtype=float)
    if numeric.ndim != 1 or len(numeric) == 0:
        raise ValueError("z-score requires a nonempty one-dimensional numeric series")
    if not np.isfinite(numeric).all():
        raise ValueError("z-score values contain NaN/inf or cannot be numeric")
    numeric_before = numeric.copy()
    mean = float(numeric.mean()); std = float(numeric.std(ddof=0))
    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError("z-score mean/std non-finite")
    if std == 0.0:
        raise ValueError("z-score undefined: population standard deviation (ddof=0) is zero")
    z = (numeric - mean) / std
    if not np.isfinite(z).all():
        raise ValueError("z-score output contains NaN/inf")
    np.testing.assert_array_equal(numeric, numeric_before)
    return z, mean, std


def zscore_flags(values: pd.Series | np.ndarray) -> np.ndarray:
    """Flag `abs(z) > 3`, strict; population standard deviation; no mutation."""
    z, _, _ = zscore_values(values)
    return np.abs(z) > C3_ZSCORE_THRESHOLD


def iqr_bounds(values: pd.Series | np.ndarray) -> dict[str, float]:
    """Q1/Q3/IQR/bounds; pandas linear interpolation explicitly; no mutation."""
    series = pd.Series(values).astype(float).copy(deep=True)
    numeric = series.to_numpy(dtype=float)
    if numeric.ndim != 1 or len(numeric) == 0:
        raise ValueError("IQR requires a nonempty one-dimensional numeric series")
    if not np.isfinite(numeric).all():
        raise ValueError("IQR values contain NaN/inf or cannot be numeric")
    numeric_before = numeric.copy()
    q1 = float(series.quantile(0.25, interpolation=C3_QUANTILE_INTERPOLATION))
    q3 = float(series.quantile(0.75, interpolation=C3_QUANTILE_INTERPOLATION))
    iqr = float(q3 - q1); lower = float(q1 - C3_IQR_MULTIPLIER * iqr); upper = float(q3 + C3_IQR_MULTIPLIER * iqr)
    output = {"Q1": q1, "Q3": q3, "IQR": iqr, "lower_bound": lower, "upper_bound": upper}
    if not np.isfinite(list(output.values())).all():
        raise ValueError("IQR bounds contain NaN/inf")
    np.testing.assert_array_equal(numeric, numeric_before)
    return output


def iqr_mask_from_bounds(values: pd.Series | np.ndarray, lower_bound: float, upper_bound: float) -> np.ndarray:
    """Strict `x < lower OR x > upper`; inclusive lower/upper boundaries are not anomalies."""
    numeric = pd.Series(values).astype(float).copy(deep=True).to_numpy(dtype=float)
    if numeric.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if not np.isfinite(numeric).all() or not np.isfinite(lower_bound) or not np.isfinite(upper_bound):
        raise ValueError("IQR mask values + bounds must be finite")
    if lower_bound > upper_bound:
        raise ValueError("lower_bound cannot exceed upper_bound")
    return (numeric < float(lower_bound)) | (numeric > float(upper_bound))


def iqr_flags(values: pd.Series | np.ndarray) -> np.ndarray:
    """IQR anomaly flags on combined `order_value_inr`; explicit linear interpolation."""
    series = pd.Series(values).astype(float).copy(deep=True); original = series.copy(deep=True)
    bounds = iqr_bounds(series)
    output = iqr_mask_from_bounds(series, bounds["lower_bound"], bounds["upper_bound"])
    pd.testing.assert_series_equal(series, original)
    return output


def isolation_forest_flags(
    X: np.ndarray, *, contamination: float = C3_CONTAMINATION, random_state: int = RANDOM_STATE
) -> tuple[np.ndarray, Any]:
    """Fit + predict; return `raw_predictions == -1`; no labels/truth; no input mutation.

    `1` inlier, `-1` anomaly. Required columns + ordering are supplied by caller.
    Only `contamination` + `random_state` are set; all other parameters are defaults.
    """
    if isinstance(contamination, bool) or not isinstance(contamination, (int, float, np.integer, np.floating)):
        raise ValueError("contamination must be numeric")
    contamination_value = float(contamination)
    if not np.isfinite(contamination_value) or not 0.0 < contamination_value <= 0.5:
        raise ValueError("contamination must be finite in (0, 0.5]")
    if isinstance(random_state, bool) or int(random_state) != random_state:
        raise ValueError("random_state must be an integer")

    X_array = np.asarray(X, dtype=float)
    if X_array.ndim != 2 or X_array.shape[1] != len(C3_ANOMALY_FEATURES):
        raise ValueError(f"X must have exactly {len(C3_ANOMALY_FEATURES)} columns in C3_ANOMALY_FEATURES order; got {X_array.shape}")
    if len(X_array) == 0 or not np.isfinite(X_array).all():
        raise ValueError("X must be finite + nonempty")
    X_before = X_array.copy()

    from sklearn.ensemble import IsolationForest

    model = IsolationForest(contamination=contamination_value, random_state=int(random_state))
    model.fit(X_array)
    raw_predictions = np.asarray(model.predict(X_array), dtype=int).ravel()
    if raw_predictions.shape != (len(X_array),) or not np.isin(raw_predictions, [-1, 1]).all():
        raise ValueError("IsolationForest predictions must contain only -1 anomaly / +1 inlier")
    anomaly_flags = raw_predictions == -1
    np.testing.assert_array_equal(X_array, X_before)
    return anomaly_flags, model


def run_c3_anomaly_detection(train: pd.DataFrame, test: pd.DataFrame, anomaly_truth: pd.DataFrame) -> dict[str, Any]:
    """C3 combined-population anomaly detection; no C4/C5; no artifacts; no mutation.

    Concatenate original cleaned train + test in order. Preserve `order_id` + row
    alignment. Apply combined-population numeric medians, at minimum to required C3
    fields. Combined imputed `order_value_inr` drives Z-score + IQR. `y_true =
    order_id.isin(anomaly_truth.order_id)`. Truth is evaluation only, never fitting,
    tuning, threshold choice, imputation, or prediction modification.
    """
    if not isinstance(train, pd.DataFrame) or not isinstance(test, pd.DataFrame):
        raise TypeError("train + test must be pandas DataFrames")
    if not isinstance(anomaly_truth, pd.DataFrame):
        raise TypeError("anomaly_truth must be a pandas DataFrame")
    if "order_id" not in anomaly_truth.columns:
        raise ValueError("anomaly_truth missing order_id")
    train_before = train.copy(deep=True); test_before = test.copy(deep=True); truth_before = anomaly_truth.copy(deep=True)

    required_columns = list(C3_REQUIRED_COLUMNS)
    for frame_name, frame in (("train", train), ("test", test)):
        missing = [c for c in required_columns if c not in frame.columns]
        if missing:
            raise ValueError(f"{frame_name} missing required C3 columns: {missing}")

    cleaned = pd.concat([train, test], ignore_index=True, sort=False).copy(deep=True)
    combined_population_size = int(len(cleaned))
    if combined_population_size == 0:
        raise ValueError("combined Part C population is empty")
    original_order_ids = cleaned["order_id"].copy(deep=True).reset_index(drop=True)
    if original_order_ids.isna().any():
        raise ValueError("order_id contains missing values")
    if int(original_order_ids.duplicated().sum()):
        raise ValueError("order_id values must be unique across combined train + test")
    if anomaly_truth["order_id"].isna().any():
        raise ValueError("anomaly_truth contains missing order_id")
    if len(anomaly_truth) != int(anomaly_truth["order_id"].nunique()):
        raise ValueError("anomaly_truth order_id values must be unique + nonmissing")
    truth_id_set = set(anomaly_truth["order_id"].tolist())
    combined_id_set = set(original_order_ids.tolist())
    unmatched_truth_ids = truth_id_set - combined_id_set
    if unmatched_truth_ids:
        raise ValueError(f"anomaly_truth IDs not found in combined orders; unmatched={list(unmatched_truth_ids)[:20]}")

    required_numeric = list(C3_ANOMALY_FEATURES)
    for col in required_numeric:
        try:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="raise").astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"required numeric column {col} cannot be converted") from exc

    # Snapshot required raw combined values for exact imputation audit + original `order_value`.
    original_required: dict[str, pd.Series] = {}
    for col in required_numeric:
        original_series = pd.to_numeric(pd.concat([train[col], test[col]], ignore_index=True, sort=False), errors="raise").astype(float)
        observed = original_series.dropna()
        if len(observed) and not np.isfinite(observed.to_numpy(dtype=float)).all():
            raise ValueError(f"required numeric column {col} contains inf/non-finite values")
        original_required[col] = original_series

    numeric_columns = [c for c in cleaned.columns if pd.api.types.is_numeric_dtype(cleaned[c])]
    for col in numeric_columns:
        series = pd.to_numeric(cleaned[col], errors="raise").astype(float) if col in required_numeric else cleaned[col].astype(float)
        observed = series.dropna()
        if len(observed) and not np.isfinite(observed.to_numpy(dtype=float)).all():
            if col in required_numeric:
                raise ValueError(f"required numeric column {col} contains inf/non-finite values")
            # Unrelated numeric columns are irrelevant to C3; leave untouched.
            continue
        if series.isna().any():
            if len(observed):
                series = series.fillna(float(observed.median()))
            elif col in required_numeric:
                raise ValueError(f"cannot median-impute required numeric column {col}: no observed values")
        cleaned[col] = series

    for col in required_numeric:
        if cleaned[col].isna().any():
            raise ValueError(f"required numeric column {col} still missing after combined median imputation")
        if not np.isfinite(cleaned[col].to_numpy(dtype=float)).all():
            raise ValueError(f"required numeric column {col} contains non-finite values")

    imputation: list[dict[str, object]] = []
    for col in required_numeric:
        original_series = original_required[col]; observed = original_series.dropna()
        if len(observed) == 0:
            raise ValueError(f"no observed combined values for required numeric column {col}")
        combined_median = float(observed.median())
        imputation.append({
            "feature": col,
            "n": combined_population_size,
            "missing_before": int(original_series.isna().sum()),
            "median": combined_median,
            "median_imputation_value": combined_median,
            "missing_after": int(cleaned[col].isna().sum()),
        })

    order_value = cleaned["order_value_inr"].astype(float).copy(deep=True); order_value_before = order_value.copy(deep=True)
    zscore_vector, zscore_mean, zscore_std = zscore_values(order_value)
    zscore_mask = np.abs(zscore_vector) > C3_ZSCORE_THRESHOLD
    np.testing.assert_array_equal(zscore_mask, zscore_flags(order_value))
    pd.testing.assert_series_equal(order_value, order_value_before)
    iqr_params = iqr_bounds(order_value); iqr_mask = iqr_flags(order_value)

    X_anomaly = cleaned.loc[:, required_numeric].to_numpy(dtype=float).copy(); X_anomaly_before = X_anomaly.copy()
    isolation_mask, isolation_model = isolation_forest_flags(X_anomaly, contamination=C3_CONTAMINATION, random_state=RANDOM_STATE)
    np.testing.assert_array_equal(X_anomaly, X_anomaly_before)
    assert required_numeric == ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]

    # Ground truth enters only after fitting/prediction, exclusively to score evaluation.
    truth_id_values = anomaly_truth["order_id"].copy(deep=True).reset_index(drop=True)
    y_true = original_order_ids.isin(truth_id_values).to_numpy(dtype=bool); truth_positive_count = int(y_true.sum())
    y_true_before = y_true.copy(); truth_positive_before = truth_positive_count
    method_flags = {C3_METHOD_NAMES[0]: zscore_mask.copy(), C3_METHOD_NAMES[1]: iqr_mask.copy(), C3_METHOD_NAMES[2]: isolation_mask.copy()}
    flags_before = {name: flags.copy() for name, flags in method_flags.items()}
    comparison_rows: list[dict[str, int | float | str]] = []

    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    for method_name in C3_METHOD_NAMES:
        flags = np.asarray(method_flags[method_name], dtype=bool)
        scores = score_binary_anomalies(y_true, flags)
        row: dict[str, int | float | str] = {
            "method": method_name, "flagged": int(scores["flagged"]), "TP": int(scores["TP"]),
            "precision": float(scores["precision"]), "recall": float(scores["recall"]), "F1": float(scores["F1"]),
        }
        tn_check, fp_check, fn_check, tp_check = confusion_matrix(y_true, flags, labels=[False, True]).ravel()
        assert tp_check == scores["TP"]
        assert fp_check == scores["FP"] == scores["flagged"] - scores["TP"]
        assert fn_check == scores["FN"] == scores["truth_positive"] - scores["TP"]
        assert tn_check == scores["TN"]
        assert int(scores["truth_positive"]) == truth_positive_count
        lib_precision = float(precision_score(y_true, flags, zero_division=0)); lib_recall = float(recall_score(y_true, flags, zero_division=0)); lib_f1 = float(f1_score(y_true, flags, zero_division=0))
        assert np.isclose(float(row["precision"]), lib_precision, atol=1e-12, rtol=0)
        assert np.isclose(float(row["recall"]), lib_recall, atol=1e-12, rtol=0)
        assert np.isclose(float(row["F1"]), lib_f1, atol=1e-12, rtol=0)
        p = float(row["precision"]); r = float(row["recall"])
        assert np.isclose(float(row["F1"]), 2 * p * r / (p + r) if p + r else 0.0, atol=1e-12, rtol=0)
        comparison_rows.append(row)

    np.testing.assert_array_equal(y_true, y_true_before); assert truth_positive_count == truth_positive_before
    for name, flags in method_flags.items():
        np.testing.assert_array_equal(flags, flags_before[name])
    pd.testing.assert_frame_equal(train, train_before); pd.testing.assert_frame_equal(test, test_before); pd.testing.assert_frame_equal(anomaly_truth, truth_before)

    evaluation_frame = pd.DataFrame({"order_id": original_order_ids.to_numpy(copy=True)})
    evaluation_frame["y_true"] = y_true
    for method_name, flags in method_flags.items():
        evaluation_frame[method_name] = flags
    if len(evaluation_frame) != combined_population_size or evaluation_frame["order_id"].tolist() != original_order_ids.tolist():
        raise AssertionError("order ID + row alignment changed")

    comparison = pd.DataFrame(comparison_rows, columns=C3_COMPARISON_COLUMNS)
    if len(comparison) != 3 or comparison["method"].tolist() != list(C3_METHOD_NAMES):
        raise AssertionError("C3 comparison must have exactly three ordered method rows")
    numeric_metric_columns = ["flagged", "TP", "precision", "recall", "F1"]
    if not np.isfinite(comparison[numeric_metric_columns].to_numpy(float)).all():
        raise ValueError("C3 metrics contain NaN/inf")

    return {
        "combined_population_size": combined_population_size,
        "truth_positive_count": truth_positive_count,
        "truth_id_matching": {
            "truth_unique_count": int(anomaly_truth["order_id"].nunique()),
            "truth_in_combined_count": int(len(truth_id_set & combined_id_set)),
            "truth_positive_count": truth_positive_count,
            "unmatched_truth_ids": [],
            "combined_unique_order_id_count": int(original_order_ids.nunique()),
        },
        "imputation": imputation,
        "combined_imputed": cleaned.reset_index(drop=True),
        "original_order_ids": original_order_ids,
        "X_anomaly": X_anomaly,
        "X_anomaly_feature_names": required_numeric,
        "zscore_mean": zscore_mean,
        "zscore_std": zscore_std,
        "zscore_std_ddof": 0,
        "zscore_threshold": C3_ZSCORE_THRESHOLD,
        "zscore_values": zscore_vector,
        "iqr_params": iqr_params,
        "isolation_forest_config": {
            "features": required_numeric,
            "contamination": C3_CONTAMINATION,
            "random_state": RANDOM_STATE,
            "predict_minus_1_means": "anomaly",
            "predict_plus_1_means": "inlier",
            "all_other_parameters": "scikit-learn defaults",
        },
        "isolation_forest_model": isolation_model,
        "y_true": y_true,
        "method_flags": method_flags,
        "evaluation_frame": evaluation_frame,
        "comparison": comparison,
    }


# ------------------------- Part C C4 Isolation Forest sensitivity -------------------------
C4_CONTAMINATION_VALUES: tuple[float, float, float] = (0.005, 0.01, 0.02)
C4_COMPARISON_COLUMNS = ["contamination", "flagged", "TP", "precision", "recall", "F1"]
C4_METHOD = "Isolation Forest"
C4_RECOMMENDATION_WORD_LIMIT = 120
ORDER_VALUE_SKEWNESS_BEFORE_LOG = 10.576142
ORDER_VALUE_SKEWNESS_AFTER_LOG = 0.667089
C4_MARKER = "# ------------------------- Part C C4 Isolation Forest sensitivity -------------------------"


def run_c4_isolation_forest_sensitivity(train: pd.DataFrame, test: pd.DataFrame, anomaly_truth: pd.DataFrame) -> dict[str, Any]:
    """C4 only: Isolation Forest `.005`,`.01`,`.02`, seed42; reuse exactly C3 outputs.

    No new preprocessing/features/feature selection; no other IsolationForest
    parameters changed; no truth passed to `fit`. C3 `X_anomaly`, `y_true`, feature
    order, combined numeric-median population, `.01`, `42`, outputs are reused and
    unmodified. `anomaly_truth` scoring only. No C5. Caller data immutable.
    """
    train_before = train.copy(deep=True); test_before = test.copy(deep=True); truth_before = anomaly_truth.copy(deep=True)
    c3 = run_c3_anomaly_detection(train, test, anomaly_truth)
    X_anomaly = np.asarray(c3["X_anomaly"], dtype=float); X_before = X_anomaly.copy()
    y_true = np.asarray(c3["y_true"], dtype=bool); y_before = y_true.copy()
    feature_names = list(c3["X_anomaly_feature_names"])
    required_features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    if feature_names != list(C3_ANOMALY_FEATURES) or feature_names != required_features:
        raise ValueError(f"C3 feature order changed: {feature_names}")
    if X_anomaly.shape != (len(y_true), len(feature_names)) or len(y_true) == 0 or not np.isfinite(X_anomaly).all():
        raise ValueError("C3 X_anomaly + y_true alignment/finite checks failed")
    if c3["isolation_forest_config"]["contamination"] != C3_CONTAMINATION or c3["isolation_forest_config"]["random_state"] != RANDOM_STATE:
        raise ValueError("C3 Isolation Forest configuration changed")

    rows: list[dict[str, int | float]] = []
    flags_by_contamination: dict[float, np.ndarray] = {}
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

    for contamination in C4_CONTAMINATION_VALUES:
        flags, model = isolation_forest_flags(X_anomaly, contamination=contamination, random_state=RANDOM_STATE)
        flags = np.asarray(flags, dtype=bool).ravel(); flags_before = flags.copy()
        scores = score_binary_anomalies(y_true, flags)
        tn, fp, fn, tp = confusion_matrix(y_true, flags, labels=[False, True]).ravel()
        flagged = int(flags.sum()); truth_positive = int(y_true.sum())
        assert flagged == scores["flagged"] == int(tp + fp)
        assert int(tp) == scores["TP"]
        assert int(fp) == scores["FP"] == flagged - int(tp)
        assert int(fn) == scores["FN"] == truth_positive - int(tp)
        assert int(tn) == scores["TN"]
        assert truth_positive == scores["truth_positive"]
        precision = float(tp / (tp + fp)) if tp + fp else 0.0
        recall = float(tp / (tp + fn)) if tp + fn else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        assert np.isclose(scores["precision"], precision, atol=1e-12, rtol=0)
        assert np.isclose(scores["recall"], recall, atol=1e-12, rtol=0)
        assert np.isclose(scores["F1"], f1, atol=1e-12, rtol=0)
        assert np.isclose(scores["precision"], precision_score(y_true, flags, zero_division=0), atol=1e-12, rtol=0)
        assert np.isclose(scores["recall"], recall_score(y_true, flags, zero_division=0), atol=1e-12, rtol=0)
        assert np.isclose(scores["F1"], f1_score(y_true, flags, zero_division=0), atol=1e-12, rtol=0)
        params = model.get_params()
        assert params["contamination"] == contamination and params["random_state"] == RANDOM_STATE
        np.testing.assert_array_equal(flags, flags_before); assert len(flags) == len(y_true)
        rows.append({
            "contamination": float(contamination), "flagged": flagged, "TP": int(tp),
            "precision": float(scores["precision"]), "recall": float(scores["recall"]), "F1": float(scores["F1"]),
        })
        flags_by_contamination[float(contamination)] = flags.copy()

    sensitivity = pd.DataFrame(rows, columns=C4_COMPARISON_COLUMNS)
    if len(sensitivity) != 3 or [float(v) for v in sensitivity["contamination"].tolist()] != list(C4_CONTAMINATION_VALUES):
        raise AssertionError("C4 sensitivity must contain exactly three ordered contamination rows")
    if not np.isfinite(sensitivity.to_numpy(float)).all():
        raise ValueError("C4 metrics contain NaN/inf")

    c3_isolation_row = c3["comparison"].loc[c3["comparison"]["method"].eq(C4_METHOD)].iloc[0].to_dict()
    c4_01 = sensitivity.loc[sensitivity["contamination"].eq(C3_CONTAMINATION)].iloc[0].to_dict()
    # Critical cross-check against existing C3, then actual repository acceptance values tested separately.
    for key in ("flagged", "TP", "precision", "recall", "F1"):
        if not np.isclose(float(c4_01[key]), float(c3_isolation_row[key]), atol=1e-12, rtol=0):
            raise ValueError(f"C4 .01 != existing C3 Isolation Forest: {key} C4={c4_01[key]} C3={c3_isolation_row[key]}")
    np.testing.assert_array_equal(flags_by_contamination[C3_CONTAMINATION], np.asarray(c3["method_flags"][C4_METHOD], dtype=bool))
    np.testing.assert_array_equal(X_anomaly, X_before); np.testing.assert_array_equal(y_true, y_before)

    recommendation = build_c4_recommendation(c3["comparison"], sensitivity)
    word_count = len(recommendation.split())
    if word_count > C4_RECOMMENDATION_WORD_LIMIT:
        raise ValueError(f"C4 recommendation has {word_count} words >120")
    pd.testing.assert_frame_equal(train, train_before); pd.testing.assert_frame_equal(test, test_before); pd.testing.assert_frame_equal(anomaly_truth, truth_before)

    return {
        "c3": c3,
        "combined_population_size": int(c3["combined_population_size"]),
        "truth_positive_count": int(c3["truth_positive_count"]),
        "X_anomaly": X_anomaly,
        "X_anomaly_feature_names": feature_names,
        "X_anomaly_shape": X_anomaly.shape,
        "X_anomaly_dtype": str(X_anomaly.dtype),
        "imputed_population_reused": True,
        "same_combined_population_as_C3": True,
        "same_median_imputation_as_C3": True,
        "same_feature_order_as_C3": True,
        "contamination_values": list(C4_CONTAMINATION_VALUES),
        "random_state": RANDOM_STATE,
        "sensitivity": sensitivity,
        "sensitivity_table": sensitivity,
        "recommendation": recommendation,
        "recommendation_word_count": word_count,
        "recommendation_word_limit": C4_RECOMMENDATION_WORD_LIMIT,
        "c3_01_consistency": True,
        "c3_isolation_forest_01": {k: c3_isolation_row[k] for k in ("flagged", "TP", "precision", "recall", "F1")},
        "order_value_inr_skewness_before_log": ORDER_VALUE_SKEWNESS_BEFORE_LOG,
        "order_value_inr_skewness_after_log": ORDER_VALUE_SKEWNESS_AFTER_LOG,
        "masking_evidence": _masking_evidence(c3["comparison"]),
    }


def _masking_evidence(c3_comparison: pd.DataFrame) -> dict[str, bool]:
    """Distinguish strong skew + observed misses; don't infer unshown masking."""
    zscore = c3_comparison.loc[c3_comparison["method"].eq("Z-score")].iloc[0]
    perfect_zscore = bool(int(zscore["flagged"]) == int(zscore["TP"]) and np.isclose(float(zscore["F1"]), 1.0, atol=1e-12, rtol=0))
    return {"strong_skew_present": ORDER_VALUE_SKEWNESS_BEFORE_LOG > 1.0, "masking_evident": not perfect_zscore}


def build_c4_recommendation(c3_comparison: pd.DataFrame, c4_sensitivity: pd.DataFrame) -> str:
    """Actual-result choice; required Z-score skew + masking; strictly <=120 words."""
    if not isinstance(c3_comparison, pd.DataFrame) or not isinstance(c4_sensitivity, pd.DataFrame):
        raise TypeError("C3 + C4 comparison tables required")
    required_c3 = {"method", "flagged", "TP", "precision", "recall", "F1"}; required_c4 = set(C4_COMPARISON_COLUMNS)
    if not required_c3.issubset(c3_comparison.columns) or not required_c4.issubset(c4_sensitivity.columns):
        raise ValueError("recommendation inputs missing required columns")
    if len(c3_comparison) != 3 or len(c4_sensitivity) != 3:
        raise ValueError("recommendation requires actual C3 three + C4 three rows")
    if not np.isfinite(c3_comparison[["flagged","TP","precision","recall","F1"]].to_numpy(float)).all() or not np.isfinite(c4_sensitivity[["flagged","TP","precision","recall","F1"]].to_numpy(float)).all():
        raise ValueError("recommendation metrics non-finite")

    zscore = c3_comparison.loc[c3_comparison["method"].eq("Z-score")].iloc[0]
    iqr = c3_comparison.loc[c3_comparison["method"].eq("IQR")].iloc[0]
    isolation = c3_comparison.loc[c3_comparison["method"].eq("Isolation Forest")].iloc[0]
    candidates = [
        ("Z-score", float(zscore["F1"]), int(zscore["flagged"]), int(zscore["TP"])),
        ("IQR", float(iqr["F1"]), int(iqr["flagged"]), int(iqr["TP"])),
        ("Isolation Forest", float(isolation["F1"]), int(isolation["flagged"]), int(isolation["TP"])),
    ]
    chosen, chosen_f1, chosen_flagged, chosen_tp = max(candidates, key=lambda item: (item[1], item[0]))
    masking_evident = _masking_evidence(c3_comparison)["masking_evident"]
    masking_sentence = "Masking is evident here." if masking_evident else "No masking failure is evident in observed results."
    iqr_f1 = float(iqr["F1"]); isolation_c4_best_f1 = float(c4_sensitivity["F1"].astype(float).max())
    result = (
        f"Serve {chosen}; F1={chosen_f1:.3f}, flagged={chosen_flagged}, TP={chosen_tp}. IQR F1={iqr_f1:.3f}; Isolation Forest best F1={isolation_c4_best_f1:.3f}. "
        f"Strong skew exists: Part A order_value_inr skewness before_log={ORDER_VALUE_SKEWNESS_BEFORE_LOG}, after_log={ORDER_VALUE_SKEWNESS_AFTER_LOG}. "
        + masking_sentence + " Z-score can fail on strongly skewed data; masking occurs when many extreme values inflate mean/std, reducing outliers' absolute z-scores."
    )
    words = result.split()
    if len(words) > C4_RECOMMENDATION_WORD_LIMIT:
        result = " ".join(words[:C4_RECOMMENDATION_WORD_LIMIT])
    return result

# ------------------------- Part C C5 item-based collaborative filtering -------------------------
C5_REQUIRED_COLUMNS = ("user_id", "restaurant_id", "rating")
C5_TEST_SIZE = 0.2
C5_RANDOM_STATE = 42
C5_SHUFFLE = True
C5_NEIGHBORS = 10
C5_TOP_K = 5
C5_RECOMMENDATION_USERS = (1, 2, 3)
C5_RATING_MIN = 1
C5_RATING_MAX = 5
C5_TIE_DECIMALS = 6
C5_MARKER = "# ------------------------- Part C C5 item-based collaborative filtering -------------------------"


def matrix_sparsity(n_ratings: int, n_users: int, n_restaurants: int) -> float:
    """Exact `1 - N_ratings / (n_users * n_restaurants)`; validate actual dimensions."""
    if isinstance(n_ratings, bool) or int(n_ratings) != n_ratings or int(n_ratings) < 0:
        raise ValueError("n_ratings must be a nonnegative integer")
    if isinstance(n_users, bool) or int(n_users) != n_users or int(n_users) < 1:
        raise ValueError("n_users must be a positive integer")
    if isinstance(n_restaurants, bool) or int(n_restaurants) != n_restaurants or int(n_restaurants) < 1:
        raise ValueError("n_restaurants must be a positive integer")
    n_ratings = int(n_ratings); n_users = int(n_users); n_restaurants = int(n_restaurants)
    if n_ratings > n_users * n_restaurants:
        raise ValueError("n_ratings cannot exceed n_users * n_restaurants")
    return float(1.0 - n_ratings / (n_users * n_restaurants))


def validate_c5_interactions(interactions: pd.DataFrame, restaurants: pd.DataFrame | None = None) -> None:
    """Validate required `user_id`,`restaurant_id`,`rating`; no mutation; user_id != customer_id."""
    if not isinstance(interactions, pd.DataFrame): raise TypeError("interactions must be a pandas DataFrame")
    missing = [c for c in C5_REQUIRED_COLUMNS if c not in interactions.columns]
    if missing: raise ValueError(f"interactions missing required columns: {missing}")
    if interactions.empty: raise ValueError("interactions is empty")
    if interactions.loc[:, list(C5_REQUIRED_COLUMNS)].isna().any().any(): raise ValueError("interactions contains missing values")
    for col in ("user_id", "restaurant_id"):
        series = interactions[col]
        if not pd.api.types.is_integer_dtype(series): raise ValueError(f"{col} must contain integers")
        if (series < 1).any(): raise ValueError(f"{col} IDs must be positive integers")
    rating = interactions["rating"]
    if not pd.api.types.is_integer_dtype(rating): raise ValueError("rating must contain integers")
    if not rating.between(C5_RATING_MIN, C5_RATING_MAX).all(): raise ValueError("ratings must be integers from 1 to 5")
    if int(interactions.duplicated(subset=["user_id", "restaurant_id"]).sum()): raise ValueError("duplicate (user_id, restaurant_id) pairs")

    if restaurants is not None:
        if not isinstance(restaurants, pd.DataFrame): raise TypeError("restaurants must be a pandas DataFrame")
        if "restaurant_id" not in restaurants.columns: raise ValueError("restaurants missing restaurant_id")
        if restaurants["restaurant_id"].isna().any(): raise ValueError("restaurants restaurant_id contains missing values")
        if not pd.api.types.is_integer_dtype(restaurants["restaurant_id"]): raise ValueError("restaurants.restaurant_id must contain integers")
        if int(restaurants["restaurant_id"].duplicated().sum()): raise ValueError("restaurants.restaurant_id must be unique")
        unmatched = set(interactions["restaurant_id"].tolist()) - set(restaurants["restaurant_id"].tolist())
        if unmatched: raise ValueError(f"interaction restaurant_id not found in restaurants.restaurant_id: {sorted(unmatched)[:20]}")


def rmse_ratings(actual: np.ndarray, predicted: np.ndarray) -> float:
    """RMSE `sqrt(mean((actual_rating - predicted_rating)**2))`; no mutation."""
    actual_array = np.asarray(actual, dtype=float); predicted_array = np.asarray(predicted, dtype=float)
    if actual_array.ndim != 1 or predicted_array.ndim != 1 or len(actual_array) != len(predicted_array): raise ValueError("actual + predicted must be aligned one-dimensional arrays")
    if len(actual_array) == 0 or not np.isfinite(actual_array).all() or not np.isfinite(predicted_array).all(): raise ValueError("RMSE values must be finite + nonempty")
    actual_before = actual_array.copy(); predicted_before = predicted_array.copy(); output = float(np.sqrt(np.mean((actual_array - predicted_array) ** 2)))
    np.testing.assert_array_equal(actual_array, actual_before); np.testing.assert_array_equal(predicted_array, predicted_before)
    if not np.isfinite(output): raise ValueError("RMSE output non-finite")
    return output


class ItemBasedRecommender:
    """Mean-centred item CF; exact neighbours + prediction + fallbacks; fitted ratings only."""

    def __init__(self, R: np.ndarray, C: np.ndarray, S: np.ndarray, user_mean: np.ndarray, global_mean: float, user_ids: list[int], restaurant_ids: list[int]):
        self.R=R; self.C=C; self.S=S; self.user_mean=user_mean; self.global_mean=float(global_mean); self.user_ids=list(user_ids); self.restaurant_ids=list(restaurant_ids)
        self.user_index={user_id:i for i,user_id in enumerate(self.user_ids)}; self.restaurant_index={restaurant_id:i for i,restaurant_id in enumerate(self.restaurant_ids)}
        self.n_users=len(self.user_ids); self.n_restaurants=len(self.restaurant_ids)

    @classmethod
    def fit(cls, ratings: pd.DataFrame, *, restaurants: pd.DataFrame | None = None) -> "ItemBasedRecommender":
        validate_c5_interactions(ratings, restaurants); original=ratings.copy(deep=True); original_index=ratings.index.copy()
        user_ids=sorted(int(v) for v in ratings["user_id"].unique()); restaurant_ids=sorted(int(v) for v in ratings["restaurant_id"].unique())
        user_index={user_id:i for i,user_id in enumerate(user_ids)}; restaurant_index={restaurant_id:i for i,restaurant_id in enumerate(restaurant_ids)}
        R=np.zeros((len(user_ids),len(restaurant_ids)),dtype=float)
        for user_id,restaurant_id,rating in ratings.loc[:,list(C5_REQUIRED_COLUMNS)].itertuples(index=False,name=None):
            R[user_index[int(user_id)],restaurant_index[int(restaurant_id)]]=float(rating)
        pd.testing.assert_frame_equal(ratings,original); assert ratings.index.equals(original_index)
        if not np.isin(R,[0,1,2,3,4,5]).all() or (R < 0).any() or np.isnan(R).any(): raise ValueError("matrix invalid")
        n_rated=np.count_nonzero(R,axis=1); rated_sum=R.sum(axis=1); global_mean=float(ratings["rating"].astype(float).mean())
        user_mean=np.divide(rated_sum,n_rated,out=np.full(len(user_ids),global_mean,dtype=float),where=n_rated>0)
        rated=R != 0.0; C=np.zeros_like(R); rated_users,rated_restaurants=np.nonzero(rated)
        C[rated_users,rated_restaurants]=R[rated_users,rated_restaurants] - user_mean[rated_users]
        np.testing.assert_allclose(C[~rated],0.0,atol=0,rtol=0)
        column_norms=np.linalg.norm(C,axis=0); denominator=np.outer(column_norms,column_norms); numerator=C.T @ C
        S=np.divide(numerator,denominator,out=np.zeros_like(numerator,dtype=float),where=denominator != 0.0)
        if S.shape != (len(restaurant_ids),len(restaurant_ids)) or not np.isfinite(S).all(): raise ValueError("similarity shape/nonfinite")
        np.testing.assert_allclose(S,S.T,atol=1e-12,rtol=0)
        return cls(R,C,S,user_mean,global_mean,user_ids,restaurant_ids)

    def _u(self,user_id:int) -> int | None:
        return self.user_index.get(int(user_id))

    def _i(self,restaurant_id:int) -> int:
        restaurant_id=int(restaurant_id)
        if restaurant_id not in self.restaurant_index: raise ValueError(f"unknown restaurant_id {restaurant_id}")
        return self.restaurant_index[restaurant_id]

    def predict(self,user_id:int,restaurant_id:int) -> float:
        """Exact prediction formula; only specified `no positive` / `no training` fallbacks."""
        i=self._i(restaurant_id); u=self._u(user_id)
        if u is None: return float(self.global_mean)
        user_mean=float(self.user_mean[u]); rated_indices=np.flatnonzero(self.R[u] != 0.0); candidates:list[tuple[float,int,int]]=[]
        for j in rated_indices.tolist():
            if j == i: continue
            similarity=float(self.S[i,j])
            if similarity > 0.0:
                output_restaurant_id=int(self.restaurant_ids[j]); candidates.append((similarity,output_restaurant_id,j))
        candidates.sort(key=lambda item:(-item[0],item[1])); selected=candidates[:C5_NEIGHBORS]
        if not selected: return user_mean
        numerator=sum(similarity * float(self.C[u,j]) for similarity,_,j in selected); denominator=sum(abs(similarity) for similarity,_,_ in selected)
        if denominator == 0.0: return user_mean
        return float(user_mean + numerator/denominator)

    def recommend(self,user_id:int,*,k:int=C5_TOP_K,exclude_rated:set[int]|None=None) -> list[dict[str,int|float]]:
        """Top-k eligible unrated; `(-round(pred,6), restaurant_id)`; no additional fallbacks."""
        if isinstance(k,bool) or int(k)!=k or int(k)<1: raise ValueError("k must be a positive integer")
        k=int(k); user_id=int(user_id); exclude_rated=set() if exclude_rated is None else {int(v) for v in exclude_rated}; output:list[dict[str,int|float]]=[]
        for restaurant_id in self.restaurant_ids:
            if restaurant_id in exclude_rated: continue
            predicted_rating=float(self.predict(user_id,restaurant_id))
            if not np.isfinite(predicted_rating): raise ValueError("non-finite recommendation prediction")
            output.append({"restaurant_id":int(restaurant_id),"predicted_rating":predicted_rating})
        output.sort(key=lambda item:(-round(float(item["predicted_rating"]),C5_TIE_DECIMALS),int(item["restaurant_id"])))
        return output[:k]


def run_c5_restaurant_recommendations(interactions:pd.DataFrame,restaurants:pd.DataFrame|None=None,*,recommendation_users:Iterable[int]=C5_RECOMMENDATION_USERS)->dict[str,Any]:
    """Exact C5 holdout + two RMSE + full-data top5; no leakage; no other parts."""
    from sklearn.model_selection import train_test_split

    validate_c5_interactions(interactions,restaurants); original=interactions.copy(deep=True); restaurants_before=restaurants.copy(deep=True) if restaurants is not None else None
    n_ratings=int(len(interactions)); n_users=int(interactions["user_id"].nunique()); n_restaurants=int(interactions["restaurant_id"].nunique()); n_cells=n_users*n_restaurants; sparsity=matrix_sparsity(n_ratings,n_users,n_restaurants)
    train,test=train_test_split(interactions,test_size=C5_TEST_SIZE,random_state=C5_RANDOM_STATE,shuffle=C5_SHUFFLE)
    train=train.copy(deep=True); test=test.copy(deep=True).reset_index(drop=True)
    train_recommender=ItemBasedRecommender.fit(train)
    test_user_ids=test["user_id"].to_numpy(dtype=int); test_restaurant_ids=test["restaurant_id"].to_numpy(dtype=int); test_actual=test["rating"].to_numpy(dtype=float); test_actual_before=test_actual.copy()
    test_pred_global=np.full(len(test),train_recommender.global_mean,dtype=float); test_pred_global_before=test_pred_global.copy(); test_pred_item=np.array([train_recommender.predict(int(u),int(i)) for u,i in zip(test_user_ids,test_restaurant_ids)],dtype=float); test_pred_item_before=test_pred_item.copy()
    global_rmse=rmse_ratings(test_actual,test_pred_global); item_rmse=rmse_ratings(test_actual,test_pred_item); lower_predictor="Item-based collaborative filtering" if item_rmse < global_rmse else "Global-mean predictor"; sparsity_percent=sparsity*100.0
    if item_rmse < global_rmse:
        comparison_reason=f"Item-based RMSE is lower; with observed sparsity {sparsity_percent:.4f}%, matching the available shared preferences and user differences adds signal beyond global mean."
    else:
        comparison_reason=f"Global-mean RMSE is lower; with observed sparsity {sparsity_percent:.4f}%, sparse shared evidence does not yet overcome global-mean prediction."
    np.testing.assert_array_equal(test_actual,test_actual_before);np.testing.assert_array_equal(test_pred_global,test_pred_global_before);np.testing.assert_array_equal(test_pred_item,test_pred_item_before)

    final_recommender=ItemBasedRecommender.fit(interactions); recommendation_users_list=[int(u) for u in recommendation_users]; rated_by_user_full={u:set() for u in recommendation_users_list}
    for user_id,restaurant_id in interactions.loc[:,["user_id","restaurant_id"]].itertuples(index=False,name=None):
        user_id=int(user_id); restaurant_id=int(restaurant_id)
        if user_id in rated_by_user_full: rated_by_user_full[user_id].add(restaurant_id)
    recommendations={user_id:final_recommender.recommend(user_id,k=C5_TOP_K,exclude_rated=rated_by_user_full.get(user_id,set())) for user_id in recommendation_users_list}
    known_restaurants=set(final_recommender.restaurant_ids)
    for user_id,recs in recommendations.items():
        if len(recs)!=C5_TOP_K: raise ValueError(f"user {user_id}: fewer than {C5_TOP_K} eligible unrated restaurants")
        if recs != sorted(recs,key=lambda item:(-round(float(item["predicted_rating"]),C5_TIE_DECIMALS),int(item["restaurant_id"]))): raise AssertionError("recommendation ordering mismatch")
        ids=[int(item["restaurant_id"]) for item in recs]; rated=rated_by_user_full.get(user_id,set())
        if len(set(ids))!=len(ids) or any(rid in rated for rid in ids) or any(rid not in known_restaurants for rid in ids): raise ValueError("recommendation exclusion/uniqueness check failed")
        if any(set(item.keys()) != {"restaurant_id","predicted_rating"} for item in recs): raise ValueError("recommendation schema check failed")
        if not np.isfinite([float(item["predicted_rating"]) for item in recs]).all(): raise ValueError("recommendation ratings non-finite")

    pd.testing.assert_frame_equal(interactions,original)
    if restaurants is not None: pd.testing.assert_frame_equal(restaurants,restaurants_before)
    return {
        "n_ratings":n_ratings,"n_users":n_users,"n_restaurants":n_restaurants,"n_cells":n_cells,"sparsity":sparsity,"sparsity_percent":sparsity_percent,
        "matrix_shape_train":train_recommender.R.shape,"matrix_shape_full":final_recommender.R.shape,"matrix_shape":final_recommender.R.shape,"unrated_entries":int((final_recommender.R == 0.0).sum()),"unrated_entries_full":int((final_recommender.R == 0.0).sum()),
        "user_id_source":"interactions.user_id; separate from customers.customer_id","restaurant_id_source":"interactions.restaurant_id; joins restaurants.restaurant_id","train_count":int(len(train)),"test_count":int(len(test)),"training_count":int(len(train)),
        "test_size":C5_TEST_SIZE,"random_state":C5_RANDOM_STATE,"shuffle":C5_SHUFFLE,"stratify":None,"global_mean":float(train_recommender.global_mean),"global_mean_train":float(train_recommender.global_mean),
        "user_mean":train_recommender.user_mean,"user_mean_train":train_recommender.user_mean,"R":train_recommender.R,"C":train_recommender.C,"S":train_recommender.S,"similarity":train_recommender.S,"user_ids":train_recommender.user_ids,"restaurant_ids":train_recommender.restaurant_ids,
        "global_rmse":global_rmse,"item_rmse":item_rmse,"item_based_rmse":item_rmse,"global_mean_rmse":global_rmse,"lower_predictor":lower_predictor,"which_predictor_lower":lower_predictor,"comparison_reason":comparison_reason,
        "test_actual":test_actual,"test_pred_global":test_pred_global,"test_pred_item":test_pred_item,"test_predictions_global":test_pred_global,"test_predictions_item":test_pred_item,"final_recommender":final_recommender,"full_recommender":final_recommender,
        "recommendation_users":recommendation_users_list,"recommendations":recommendations,"top5":recommendations,
    }
