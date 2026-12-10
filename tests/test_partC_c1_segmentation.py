"""Focused tests for Part C C1 only; synthetic in-memory data; no repo writes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

from scripts.partC_c1_segmentation import markdown_table
from src.customer_intelligence import (
    C1_EXCLUDED_COLUMNS,
    C1_FEATURES,
    DEFAULT_K_VALUES,
    N_INIT,
    RANDOM_STATE,
    DunnIndexUndefined,
    dunn_index,
    kmeans_comparison,
    prepare_c1_features,
    run_c1_segmentation,
)


def synthetic_customers(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "city": (["Delhi", "Mumbai", "Pune"] * n)[:n],
            "monthly_orders": rng.uniform(1, 12, n),
            "avg_order_value_inr": rng.uniform(150, 750, n),
            "promo_share": rng.uniform(0, .6, n),
            "late_night_share": rng.uniform(0, .5, n),
            "unrelated_text": (["do-not-use"] * n),
        }
    )
    return df


# ---------- exact Dunn known-distance + edge tests ----------

def test_dunn_index_exact_small_synthetic_dataset_known_distances() -> None:
    X = np.array([[0.0], [1.0], [4.0], [5.0]])
    labels = np.array([0, 0, 1, 1])
    X_before = X.copy(); labels_before = labels.copy()
    # cluster0 pair distance1; cluster1 pair distance1; max_intra=1
    # cross distances: 4,5,3,4; min_inter=3; Dunn=3/1=3
    assert dunn_index(X, labels) == pytest.approx(3.0, abs=1e-12)
    np.testing.assert_array_equal(X, X_before)
    np.testing.assert_array_equal(labels, labels_before)


def test_dunn_known_two_dimensional_distance_ratio() -> None:
    # cluster0 (0,0),(0,2): intra2; cluster1(4,0),(4,2): intra2; max_intra2
    # cross minimum4; Dunn=4/2=2
    X = np.array([[0, 0], [0, 2], [4, 0], [4, 2]], dtype=float)
    labels = np.array(["a", "a", "b", "b"])
    assert dunn_index(X, labels) == pytest.approx(2.0, abs=1e-12)


def test_singleton_clusters_contribute_inter_but_not_intra_distances() -> None:
    X = np.array([[0.0], [1.0], [4.0], [5.0], [20.0]])
    labels = np.array([0, 0, 1, 1, 2])
    # singleton cluster does not add intra pair; it need not change min if its inter pairs are farther.
    assert dunn_index(X, labels) == pytest.approx(3.0, abs=1e-12)


def test_singleton_cluster_can_supply_minimum_inter_distance() -> None:
    # cluster0 has intra pair length1; cluster1 intra pair length1;
    # singleton at x=.5 supplies smaller inter-cluster pairs.
    X = np.array([[0.0], [1.0], [4.0], [5.0], [.5]])
    labels = np.array([0, 0, 1, 1, 2])
    assert dunn_index(X, labels) == pytest.approx(.5, abs=1e-12)


def test_zero_numerator_is_allowed_when_denominator_positive() -> None:
    X = np.array([[0.0], [1.0], [0.0], [1.0]])
    labels = np.array([0, 0, 1, 1])
    # cross points coincide => min_inter=0; cluster intra max=1 => Dunn=0
    assert dunn_index(X, labels) == pytest.approx(0.0, abs=1e-12)


def test_zero_max_intra_distance_raises_explicitly() -> None:
    X = np.array([[0.0], [0.0], [1.0]])
    labels = np.array([0, 0, 1])
    with pytest.raises(DunnIndexUndefined, match="maximum intra-cluster.*zero"):
        dunn_index(X, labels)


def test_zero_max_intra_distance_with_singleton_and_identical_points_raises() -> None:
    X = np.array([[0.0], [0.0], [1.0], [5.0]])
    labels = np.array([0, 0, 1, 2])  # cluster1 singleton + cluster0 identical + cluster2 singleton
    with pytest.raises(DunnIndexUndefined, match="zero"):
        dunn_index(X, labels)


def test_all_singleton_clusters_no_intra_pairs_raises_explicitly() -> None:
    X = np.array([[0.0], [1.0], [4.0]])
    labels = np.array([0, 1, 2])
    with pytest.raises(DunnIndexUndefined, match="no intra-cluster point pairs"):
        dunn_index(X, labels)


def test_fewer_than_two_clusters_raises() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    labels = np.array([0, 0, 0])
    with pytest.raises(DunnIndexUndefined, match="fewer than two clusters"):
        dunn_index(X, labels)


def test_single_cluster_raises() -> None:
    X = np.array([[0.0], [1.0]])
    labels = np.array([0, 0])
    with pytest.raises(DunnIndexUndefined, match="fewer than two clusters"):
        dunn_index(X, labels)


@pytest.mark.parametrize(
    "X,labels",
    [
        (np.array([[0.0], [np.nan]]), np.array([0, 1])),
        (np.array([[0.0], [np.inf]]), np.array([0, 1])),
        (np.array([[0.0], [1.0]]), np.array([0, np.nan])),
        (np.array([[0.0], [1.0]]), np.array([[0, 1]])),
        (np.array([[0.0], [1.0]]), np.array([0, 1, 2])),
        (np.array([0.0, 1.0]), np.array([0, 1])),
    ],
)
def test_dunn_rejects_invalid_values_and_shapes(X: np.ndarray, labels: np.ndarray) -> None:
    with pytest.raises(ValueError):
        dunn_index(X, labels)


# ---------- feature preparation ----------

def test_loads_exactly_four_features_and_excludes_id_city_unrelated() -> None:
    df = synthetic_customers()
    original_df = df.copy(deep=True)
    original_unscaled, X_scaled, _ = prepare_c1_features(df)
    assert list(original_unscaled.columns) == list(C1_FEATURES)
    assert list(original_unscaled.columns) == ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    assert X_scaled.shape == (len(df), 4)
    assert "customer_id" in C1_EXCLUDED_COLUMNS and "city" in C1_EXCLUDED_COLUMNS
    assert set(C1_EXCLUDED_COLUMNS).isdisjoint(C1_FEATURES)
    assert "unrelated_text" not in original_unscaled.columns
    pd.testing.assert_frame_equal(df, original_df)


def test_original_unscaled_copy_is_preserved_and_scaled_separate() -> None:
    df = synthetic_customers(100)
    original_unscaled, X_scaled, scaler = prepare_c1_features(df)
    expected_original = df.loc[:, list(C1_FEATURES)].copy(deep=True)
    pd.testing.assert_frame_equal(original_unscaled, expected_original)
    assert not np.allclose(original_unscaled.to_numpy(float), X_scaled)
    np.testing.assert_allclose(X_scaled.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(X_scaled.std(axis=0, ddof=0), 1.0, atol=1e-12)
    np.testing.assert_allclose(scaler.mean_, expected_original.mean(axis=0).to_numpy(float), atol=1e-12)


def test_returned_original_copy_does_not_alias_input() -> None:
    df = synthetic_customers(30)
    df_before = df.copy(deep=True)
    original_unscaled, _, _ = prepare_c1_features(df)
    original_unscaled.iloc[0, 0] = -999.0
    pd.testing.assert_frame_equal(df, df_before)


def test_input_immutability_through_c1_pipeline() -> None:
    df = synthetic_customers(100)
    df_before = df.copy(deep=True)
    run_c1_segmentation(df)
    pd.testing.assert_frame_equal(df, df_before)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf, "not-a-number", None])
def test_rejects_missing_or_nonfinite_required_feature(bad_value: object) -> None:
    df = synthetic_customers(30)
    df[C1_FEATURES[0]] = df[C1_FEATURES[0]].astype(object)
    df.loc[0, C1_FEATURES[0]] = bad_value
    with pytest.raises(ValueError):
        prepare_c1_features(df)


def test_rejects_missing_required_feature_and_extra_columns_are_allowed() -> None:
    df = synthetic_customers(30)
    df_extra = df.copy(); df_extra["extra"] = 123
    prepare_c1_features(df_extra)
    with pytest.raises(ValueError, match="missing required"):
        prepare_c1_features(df.drop(columns=[C1_FEATURES[0]]))


# ---------- KMeans outputs + reproducibility ----------

def test_wcss_matches_sklearn_inertia_and_recomputed_within_cluster_sum_squares() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 4))
    results, models, labels = kmeans_comparison(X, k_values=[3])
    model = models[3]
    kmeans_labels = model.predict(X)
    recomputed = float(np.sum((X - model.cluster_centers_[kmeans_labels]) ** 2))
    assert results.loc[0, "WCSS"] == pytest.approx(float(model.inertia_), abs=1e-10)
    assert results.loc[0, "WCSS"] == pytest.approx(recomputed, abs=1e-10)
    np.testing.assert_array_equal(labels[3], np.asarray(model.labels_, dtype=int))
    assert N_INIT == 10 and RANDOM_STATE == 42
    # Verify exactly required constructor parameters + library defaults remain untouched.
    assert model.n_init == N_INIT
    assert model.random_state == RANDOM_STATE


def test_direct_kmeans_inertia_consistency_with_required_parameters() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(100, 4))
    direct = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X)
    _, models, _ = kmeans_comparison(X, k_values=[4])
    assert models[4].inertia_ == pytest.approx(direct.inertia_, abs=1e-10)
    np.testing.assert_allclose(models[4].cluster_centers_, direct.cluster_centers_, atol=1e-10)


def test_kmeans_deterministic_results_and_labels() -> None:
    df = synthetic_customers(150)
    first = run_c1_segmentation(df)
    second = run_c1_segmentation(df.copy(deep=True))
    pd.testing.assert_frame_equal(first["results"], second["results"], check_exact=False, atol=1e-12, rtol=0)
    for k in DEFAULT_K_VALUES:
        np.testing.assert_array_equal(first["labels"][k], second["labels"][k])
        np.testing.assert_allclose(first["models"][k].cluster_centers_, second["models"][k].cluster_centers_, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(first["original_unscaled"], second["original_unscaled"])


def test_k_values_2_through_7_default_and_six_row_output() -> None:
    assert DEFAULT_K_VALUES == (2, 3, 4, 5, 6, 7)
    result = run_c1_segmentation(synthetic_customers(100))
    table = result["results"]
    assert len(table) == 6
    assert table.columns.tolist() == ["K", "WCSS", "Dunn"]
    assert table["K"].tolist() == [2, 3, 4, 5, 6, 7]
    assert sorted(result["models"].keys()) == [2, 3, 4, 5, 6, 7]
    assert sorted(result["labels"].keys()) == [2, 3, 4, 5, 6, 7]


def test_fresh_model_per_k_and_correct_output_shapes() -> None:
    n = 120
    result = run_c1_segmentation(synthetic_customers(n))
    models = result["models"]
    assert len({id(model) for model in models.values()}) == 6
    X_scaled = result["X_scaled"]
    for k, model in models.items():
        assert isinstance(model, KMeans)
        assert model.cluster_centers_.shape == (k, 4)
        assert result["labels"][k].shape == (n,)
        assert np.isfinite(model.cluster_centers_).all()
        assert len(np.unique(result["labels"][k])) >= 1
        # recomputed transform dimensions
        assert model.transform(X_scaled).shape == (n, k)
    assert result["original_unscaled"].shape == (n, 4)
    assert result["X_scaled"].shape == (n, 4)
    assert np.isfinite(result["results"][["WCSS", "Dunn"]].to_numpy(float)).all()


def test_explicit_k_values_still_works_but_default_is_not_hardcoded_k_choice() -> None:
    result = kmeans_comparison(np.random.default_rng(0).normal(size=(50, 4)), k_values=[2, 7])[0]
    assert result["K"].tolist() == [2, 7]
    assert DEFAULT_K_VALUES == (2, 3, 4, 5, 6, 7)
    assert not hasattr(run_c1_segmentation, "preferred_k")


def test_markdown_table_six_rows_no_tabulate() -> None:
    text = markdown_table(["K", "WCSS", "Dunn"], [[k, float(k), float(k + 1)] for k in range(2, 8)])
    assert len(text.splitlines()) == 8
    assert text.startswith("| K | WCSS | Dunn |")
    assert text.count("\n|") == 7
