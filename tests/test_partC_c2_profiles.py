"""Focused C2 profiling + PCA tests; synthetic + existing read-only repo data; no writes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from src.customer_intelligence import (
    C1_FEATURES,
    C2_ACTIONS,
    C2_BUSINESS_NAMES,
    C2_REQUIRED_PROFILE_COLUMNS,
    C2_SELECTED_K,
    N_INIT,
    PCA_LIMITATIONS,
    PCA_N_COMPONENTS,
    RANDOM_STATE,
    n_components_for_95,
    run_c2_profiling,
)

PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
FEATURES = list(C1_FEATURES)


def synthetic_customers(per_cluster: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = per_cluster * 3
    # Three separated actual clusters + deterministic variation; IDs/city/extra excluded.
    block = np.arange(n) % 3
    centers = np.array(
        [
            [3, 300, .1, .1],
            [8, 500, .45, .08],
            [5, 650, .1, .4],
        ], dtype=float,
    )
    scales = np.array([.4, 35, .04, .03])
    values = centers[block] + rng.normal(0, scales, size=(n, 4))
    values[:, 1] = np.maximum(values[:, 1], 150)
    values[:, 2:] = np.clip(values[:, 2:], 0, .61)
    df = pd.DataFrame(values, columns=FEATURES)
    df.insert(0, "customer_id", np.arange(1, n + 1))
    df.insert(1, "city", (["Delhi", "Mumbai", "Pune"] * n)[:n])
    df["unrelated"] = "exclude"
    return df


# ---------- C2 segment profile ----------

def test_profile_row_count_selected_k_and_cluster_id_ordering() -> None:
    result = run_c2_profiling(synthetic_customers())
    profile = result["segment_profile"]
    assert result["selected_K"] == C2_SELECTED_K == 3
    assert len(profile) == C2_SELECTED_K
    assert profile.columns.tolist() == C2_REQUIRED_PROFILE_COLUMNS
    assert profile["segment_id"].tolist() == sorted(profile["segment_id"].tolist()) == [0, 1, 2]
    assert profile["segment_id"].is_unique
    assert result["cluster_labels"].shape == (len(synthetic_customers()),)
    assert sorted(np.unique(result["cluster_labels"]).tolist()) == [0, 1, 2]


def test_segment_sizes_sum_customer_count_and_positive_integer_counts() -> None:
    df = synthetic_customers(40)
    result = run_c2_profiling(df)
    sizes = result["segment_profile"]["size"]
    assert int(sizes.sum()) == len(df) == 120
    assert (sizes > 0).all()
    assert np.equal(sizes, sizes.astype(int)).all()


def test_profile_means_match_independent_groupby_not_sums() -> None:
    result = run_c2_profiling(synthetic_customers())
    original_unscaled = result["original_unscaled"]
    assert original_unscaled.columns.tolist() == FEATURES
    labelled = original_unscaled.copy(deep=True)
    labelled["segment_id"] = result["cluster_labels"]
    independent_size = labelled.groupby("segment_id", sort=True).size()
    independent_means = labelled.groupby("segment_id", sort=True)[FEATURES].mean()
    profile = result["segment_profile"].set_index("segment_id")
    pd.testing.assert_series_equal(profile["size"], independent_size.rename("size"), check_dtype=False)
    pd.testing.assert_frame_equal(profile[FEATURES], independent_means, check_dtype=False)
    assert not np.allclose(profile[FEATURES].to_numpy(float), independent_means.to_numpy(float) * independent_size.to_numpy()[:, None])


def test_original_unscaled_not_scaled_values_used_for_profiles() -> None:
    df = synthetic_customers()
    result = run_c2_profiling(df)
    expected = df.loc[:, FEATURES].copy(deep=True)
    pd.testing.assert_frame_equal(result["original_unscaled"], expected, check_dtype=False)
    assert result["X_scaled"].shape == (len(df), 4)
    np.testing.assert_allclose(result["X_scaled"].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(result["X_scaled"].std(axis=0, ddof=0), 1.0, atol=1e-12)


def test_customer_to_cluster_assignments_retained_and_ordered_with_original_customer_id() -> None:
    df = synthetic_customers()
    result = run_c2_profiling(df)
    assignments = result["cluster_assignments"]
    assert len(assignments) == len(df)
    assert assignments.columns.tolist() == ["customer_id", "segment_id"]
    np.testing.assert_array_equal(assignments["customer_id"].to_numpy(), df["customer_id"].to_numpy())
    np.testing.assert_array_equal(assignments["segment_id"].to_numpy(), result["cluster_labels"])
    assert assignments["customer_id"].is_unique


def test_business_names_and_concrete_actions_present_and_nonempty() -> None:
    result = run_c2_profiling(synthetic_customers())
    profile = result["segment_profile"]
    assert profile["business_name"].str.strip().ne("").all()
    assert profile["action"].str.strip().ne("").all()
    assert profile["business_name"].map(type).eq(str).all()
    assert profile["action"].map(type).eq(str).all()
    assert len(profile["business_name"].unique()) == C2_SELECTED_K
    # Specific action verbs + measurement, not generic one-word marketing labels.
    assert profile["action"].str.len().min() > 60
    assert profile["action"].str.contains("measure", case=False).all()
    for segment_id in range(C2_SELECTED_K):
        assert profile.loc[profile.segment_id == segment_id, "business_name"].iloc[0] == C2_BUSINESS_NAMES[segment_id]
        assert profile.loc[profile.segment_id == segment_id, "action"].iloc[0] == C2_ACTIONS[segment_id]


def test_actual_repository_business_names_and_actions_are_data_grounded() -> None:
    customers = pd.read_csv(PROJECT_ROOT / "data" / "customers.csv")
    result = run_c2_profiling(customers)
    profile = result["segment_profile"].set_index("segment_id")
    original = result["original_unscaled"]
    overall = original.mean(axis=0)
    profile_with_means = profile

    # Cluster0: highest average value + highest late-night share.
    c0 = profile_with_means.loc[0]
    assert c0.avg_order_value_inr == profile_with_means.avg_order_value_inr.max()
    assert c0.late_night_share == profile_with_means.late_night_share.max()
    assert c0.avg_order_value_inr > overall.avg_order_value_inr
    assert c0.late_night_share > overall.late_night_share
    assert "Late-night" in c0.business_name and "high-value" in c0.business_name
    assert "late-night" in c0.action.lower() and "measure" in c0.action.lower()

    # Cluster1: lowest monthly orders + lowest average value.
    c1 = profile_with_means.loc[1]
    assert c1.monthly_orders == profile_with_means.monthly_orders.min()
    assert c1.avg_order_value_inr == profile_with_means.avg_order_value_inr.min()
    assert c1.monthly_orders < overall.monthly_orders
    assert c1.avg_order_value_inr < overall.avg_order_value_inr
    assert "Occasional" in c1.business_name and "low-value" in c1.business_name
    assert "value bundle" in c1.action.lower() and "measure" in c1.action.lower()

    # Cluster2: highest monthly orders + highest promo share.
    c2 = profile_with_means.loc[2]
    assert c2.monthly_orders == profile_with_means.monthly_orders.max()
    assert c2.promo_share == profile_with_means.promo_share.max()
    assert c2.monthly_orders > overall.monthly_orders
    assert c2.promo_share > overall.promo_share
    assert "Promo-heavy" in c2.business_name and "frequent" in c2.business_name
    assert "loyalty" in c2.action.lower() and "measure" in c2.action.lower()


def test_no_manual_relabeling_cluster_ids_match_kmeans_labels() -> None:
    df = synthetic_customers()
    result = run_c2_profiling(df)
    X = result["X_scaled"]
    direct = KMeans(n_clusters=3, n_init=N_INIT, random_state=RANDOM_STATE).fit_predict(X)
    np.testing.assert_array_equal(result["cluster_labels"], direct)
    np.testing.assert_array_equal(result["kmeans"].labels_, direct)
    assert result["segment_profile"]["segment_id"].tolist() == [0, 1, 2]


# ---------- PCA ----------

def test_pca_exactly_four_standardized_features_no_extra_features() -> None:
    result = run_c2_profiling(synthetic_customers())
    pca = result["pca"]
    assert isinstance(pca, PCA)
    assert pca.n_components == PCA_N_COMPONENTS == 4
    assert pca.n_features_in_ == 4
    assert result["X_scaled"].shape[1] == 4
    assert pca.components_.shape == (4, 4)
    assert pca.components_.shape[1] == len(FEATURES)
    # IDs/city/unrelated are absent by construction; no extras can enter X_scaled.
    assert len(FEATURES) == len(set(FEATURES)) == 4


def test_pca_output_shapes_and_four_explained_variance_ratios() -> None:
    df = synthetic_customers()
    result = run_c2_profiling(df)
    variance = result["pca_explained_variance"]
    assert len(variance) == 4
    assert variance.columns.tolist() == ["component", "explained_variance_ratio", "cumulative_explained_variance"]
    assert variance["component"].tolist() == ["PC1", "PC2", "PC3", "PC4"]
    ratios = variance["explained_variance_ratio"].to_numpy(float)
    assert ratios.shape == (4,)
    np.testing.assert_allclose(ratios, result["pca"].explained_variance_ratio_)
    assert ((ratios >= 0) & (ratios <= 1)).all()
    assert np.isfinite(ratios).all()
    transformed_all = result["pca"].transform(result["X_scaled"])
    assert transformed_all.shape == (len(df), 4)


def test_cumulative_variance_and_sum_within_1e6() -> None:
    result = run_c2_profiling(synthetic_customers())
    ratios = result["pca"].explained_variance_ratio_
    expected_cumulative = np.cumsum(ratios)
    actual_cumulative = result["pca_explained_variance"]["cumulative_explained_variance"].to_numpy(float)
    np.testing.assert_allclose(actual_cumulative, expected_cumulative, atol=1e-12, rtol=0)
    np.testing.assert_allclose(result["cumulative_explained_variance"], expected_cumulative, atol=1e-12, rtol=0)
    assert abs(float(ratios.sum()) - 1.0) <= 1e-6
    assert abs(float(actual_cumulative[-1]) - 1.0) <= 1e-6


@pytest.mark.parametrize(
    "cumulative,expected",
    [
        ([.4, .7, .9, 1.0], 4),
        ([.95, .96, .98, 1.0], 1),
        ([.4, .95, .98, 1.0], 2),
        ([.25, .5, .75, 1.0], 4),
        ([.94, .945, .95, 1.0], 3),
    ],
)
def test_n_components_for_95_first_count_reaching_target(cumulative: list[float], expected: int) -> None:
    assert n_components_for_95(cumulative) == expected


@pytest.mark.parametrize("bad", [[], [.4, .7], [.4, .3, .9, 1.0], [.4, .7, 1.1, 1.0], [.4, .7, .9, np.nan], [.4, .7, .9, np.inf], [.4, .7, .9, .8]])
def test_n_components_for_95_invalid_or_no_threshold_edges(bad: list[float]) -> None:
    with pytest.raises(ValueError):
        n_components_for_95(bad)


def test_n_components_for_95_actual_pca_output() -> None:
    result = run_c2_profiling(synthetic_customers())
    cumulative = result["pca_explained_variance"]["cumulative_explained_variance"].to_numpy(float)
    expected = int(np.flatnonzero(cumulative >= .95)[0] + 1)
    assert result["n_components_for_95%"] == expected
    assert n_components_for_95(cumulative) == expected
    assert result["n_components_for_95%"] == n_components_for_95(cumulative)


def test_cluster_center_transformation_matches_pca_transform_first_two_columns() -> None:
    result = run_c2_profiling(synthetic_customers())
    kmeans = result["kmeans"]
    pca = result["pca"]
    expected = pca.transform(kmeans.cluster_centers_)[:, :2]
    actual = result["cluster_centre_pca"]
    assert actual.columns.tolist() == ["cluster", "PC1", "PC2"]
    assert len(actual) == C2_SELECTED_K
    assert actual["cluster"].tolist() == sorted(actual["cluster"].tolist()) == [0, 1, 2]
    np.testing.assert_allclose(actual[["PC1", "PC2"]].to_numpy(float), expected, atol=1e-12, rtol=0)
    assert actual[["PC1", "PC2"]].shape == (3, 2)
    # Not individual-customer coordinates + not 4D output.
    assert len(actual) != len(result["X_scaled"])


def test_independent_pca_fit_matches_components_explained_and_centres() -> None:
    result = run_c2_profiling(synthetic_customers())
    independent = PCA(n_components=4).fit(result["X_scaled"])
    np.testing.assert_allclose(result["pca"].components_, independent.components_, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result["pca"].explained_variance_ratio_, independent.explained_variance_ratio_, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result["cluster_centre_pca"][["PC1", "PC2"]], independent.transform(result["kmeans"].cluster_centers_)[:, :2], atol=1e-10, rtol=0)


# ---------- exactly two PCA limitation sentences ----------

def test_pca_limitations_exactly_two_accurate_relevant_sentences() -> None:
    result = run_c2_profiling(synthetic_customers())
    limitations = result["pca_limitations"]
    assert len(limitations) == len(PCA_LIMITATIONS) == 2
    for sentence in limitations:
        assert isinstance(sentence, str) and sentence.strip()
        assert sentence.endswith(".")
        assert sentence.count(".") == 1
    combined = " ".join(limitations).lower()
    assert "loss" in combined or "discard" in combined or "discards" in combined
    assert "pc3" in combined and "pc4" in combined
    assert "linear combinations" in combined
    assert "not intrinsically interpretable" in combined or "not.*interpretable" in combined
    assert "four standardised" in combined or "four standardized" in combined or "four-dimensional" in combined


# ---------- immutability / repeat / invalid ----------

def test_deterministic_repeated_execution() -> None:
    df = synthetic_customers(50)
    df_before = df.copy(deep=True)
    first = run_c2_profiling(df)
    second = run_c2_profiling(df.copy(deep=True))
    pd.testing.assert_frame_equal(first["segment_profile"], second["segment_profile"], check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(first["pca_explained_variance"], second["pca_explained_variance"], check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(first["cluster_centre_pca"], second["cluster_centre_pca"], check_exact=False, atol=1e-12, rtol=0)
    pd.testing.assert_frame_equal(first["cluster_assignments"], second["cluster_assignments"])
    np.testing.assert_array_equal(first["cluster_labels"], second["cluster_labels"])
    pd.testing.assert_frame_equal(df, df_before)


def test_input_immutability_original_and_feature_block() -> None:
    df = synthetic_customers()
    before = df.copy(deep=True)
    result = run_c2_profiling(df)
    pd.testing.assert_frame_equal(df, before)
    original_snapshot = result["original_unscaled"].copy(deep=True)
    _ = run_c2_profiling(df)
    pd.testing.assert_frame_equal(result["original_unscaled"], original_snapshot)
    pd.testing.assert_frame_equal(df, before)


def test_output_copy_behaviour_does_not_mutate_input_or_other_results() -> None:
    df = synthetic_customers()
    df_before = df.copy(deep=True)
    result = run_c2_profiling(df)
    profile_before = result["segment_profile"].copy(deep=True)
    result["original_unscaled"].iloc[0, 0] = -999
    result["X_scaled"][0, 0] = 999
    result["cluster_centre_pca"].iloc[0, 1] = 999
    pd.testing.assert_frame_equal(df, df_before)
    pd.testing.assert_frame_equal(result["segment_profile"], profile_before)


@pytest.mark.parametrize("n_clusters", [1, 2, 4, 7, 0, -1, True, False, 3.0, "3", None])
def test_invalid_n_clusters_rejected(n_clusters: object) -> None:
    with pytest.raises(ValueError):
        run_c2_profiling(synthetic_customers(), n_clusters=n_clusters)  # type: ignore[arg-type]


def test_invalid_inputs_rejected() -> None:
    with pytest.raises(TypeError):
        run_c2_profiling([])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        run_c2_profiling(pd.DataFrame(columns=FEATURES))
    with pytest.raises(ValueError, match="missing required"):
        run_c2_profiling(synthetic_customers().drop(columns=[FEATURES[0]]))
    for bad in [np.nan, np.inf, -np.inf, "not-a-number", None]:
        df = synthetic_customers()
        df[FEATURES[0]] = df[FEATURES[0]].astype(object)
        df.loc[0, FEATURES[0]] = bad
        with pytest.raises(ValueError):
            run_c2_profiling(df)
    with pytest.raises(ValueError):
        run_c2_profiling(synthetic_customers(1))  # < K but otherwise insufficient separated clusters
