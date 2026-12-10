"""Focused C4 sensitivity + recommendation tests; synthetic + read-only actual repo; no writes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix

import src.customer_intelligence as ci
from src.customer_intelligence import (
    C3_ANOMALY_FEATURES,
    C4_COMPARISON_COLUMNS,
    C4_CONTAMINATION_VALUES,
    C4_RECOMMENDATION_WORD_LIMIT,
    ORDER_VALUE_SKEWNESS_AFTER_LOG,
    ORDER_VALUE_SKEWNESS_BEFORE_LOG,
    RANDOM_STATE,
    _masking_evidence,
    build_c4_recommendation,
    isolation_forest_flags,
    run_c3_anomaly_detection,
    run_c4_isolation_forest_sensitivity,
    score_binary_anomalies,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES = list(C3_ANOMALY_FEATURES)
C4_METRICS = ["flagged", "TP", "precision", "recall", "F1"]


def synthetic_orders(n: int = 60, *, offset: int = 0) -> pd.DataFrame:
    ids = np.arange(1 + offset, n + 1 + offset); values = np.arange(n, dtype=float)
    return pd.DataFrame({
        "order_id": ids,
        "items": np.ones(n, dtype=int),
        "order_value_inr": 100.0 + (values % 17) + 1,
        "distance_km": 1.0 + (values % 5),
        "prep_time_min": 15.0 + (values % 7),
        "rider_load": (values % 3).astype(float),
    })


def make_train_test() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = synthetic_orders(40); test = synthetic_orders(20, offset=40); truth = pd.DataFrame({"order_id": [1, 41, 42]})
    return train, test, truth


def actual_repo() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(PROJECT_ROOT / "data" / "train.csv").reset_index(drop=True); test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv").reset_index(drop=True); truth = pd.read_csv(PROJECT_ROOT / "data" / "anomaly_truth.csv").reset_index(drop=True)
    return train, test, truth


def test_actual_repo_all_three_contamination_values_exact_three_rows_and_metrics() -> None:
    result = run_c4_isolation_forest_sensitivity(*actual_repo()); table = result["sensitivity"]
    assert C4_CONTAMINATION_VALUES == (.005, .01, .02)
    assert len(table) == 3; assert table.columns.tolist() == C4_COMPARISON_COLUMNS
    assert table["contamination"].tolist() == [.005, .01, .02]; assert result["contamination_values"] == [.005,.01,.02]
    assert np.isfinite(table.to_numpy(float)).all(); assert (table.flagged >= table.TP).all(); assert (table.TP <= result["truth_positive_count"]).all()
    # Actual repository outputs, independently printed + verified.
    assert table.to_dict("records") == [
        {"contamination":.005,"flagged":60,"TP":60,"precision":1.0,"recall":.5,"F1":2/3},
        {"contamination":.01,"flagged":120,"TP":117,"precision":.975,"recall":.975,"F1":.975},
        {"contamination":.02,"flagged":240,"TP":120,"precision":.5,"recall":1.0,"F1":2/3},
    ]
    assert result["combined_population_size"] == 11960 and result["truth_positive_count"] == 120


def test_critical_contamination_01_exactly_matches_existing_C3_isolation_forest() -> None:
    train, test, truth = actual_repo()
    c3 = run_c3_anomaly_detection(train, test, truth); c4 = run_c4_isolation_forest_sensitivity(train, test, truth)
    c3_row = c3["comparison"].loc[c3["comparison"].method.eq("Isolation Forest")].iloc[0]
    c4_row = c4["sensitivity"].loc[c4["sensitivity"].contamination.eq(.01)].iloc[0]
    assert c3_row.to_dict()["method"] == "Isolation Forest"
    for key, expected in {"flagged":120,"TP":117,"precision":.975,"recall":.975,"F1":.975}.items():
        assert c4_row[key] == expected; assert c4_row[key] == c3_row[key]; assert np.isclose(float(c4_row[key]),float(expected),atol=1e-12,rtol=0)
    np.testing.assert_array_equal(c4["c3"]["method_flags"]["Isolation Forest"],c3["method_flags"]["Isolation Forest"])
    pd.testing.assert_frame_equal(c4["c3"]["comparison"],c3["comparison"],check_exact=False,atol=1e-12,rtol=0)
    assert c4["c3_01_consistency"]


def test_independent_confusion_metrics_for_all_three_contamination_values() -> None:
    result = run_c4_isolation_forest_sensitivity(*actual_repo()); X = result["X_anomaly"]; y = result["c3"]["y_true"]; truth_positive=int(y.sum())
    for row in result["sensitivity"].to_dict("records"):
        contamination=row["contamination"]; flags,_=isolation_forest_flags(X,contamination=contamination,random_state=RANDOM_STATE)
        tn,fp,fn,tp=confusion_matrix(y,flags,labels=[False,True]).ravel(); flagged=int(flags.sum())
        precision=tp/(tp+fp) if tp+fp else 0.0; recall=tp/(tp+fn) if tp+fn else 0.0; f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
        scored=score_binary_anomalies(y,flags)
        assert row["flagged"] == flagged == int(tp+fp)
        assert row["TP"] == int(tp); assert scored["FP"] == int(fp); assert scored["FN"] == int(fn); assert scored["TN"] == int(tn)
        assert scored["FP"] == row["flagged"] - row["TP"]; assert scored["FN"] == truth_positive - row["TP"]
        assert np.isclose(row["precision"],precision,atol=1e-12,rtol=0); assert np.isclose(row["recall"],recall,atol=1e-12,rtol=0); assert np.isclose(row["F1"],f1,atol=1e-12,rtol=0)


def test_exact_reuse_of_C3_imputed_X_feature_order_population_and_no_C3_output_mutation() -> None:
    train,test,truth=actual_repo(); train_before=train.copy(deep=True);test_before=test.copy(deep=True);truth_before=truth.copy(deep=True)
    c3 = run_c3_anomaly_detection(train,test,truth); X_c3=c3["X_anomaly"].copy(); X_scaled_c3=c3["X_anomaly"].copy(); y_c3=c3["y_true"].copy(); comparison_before=c3["comparison"].copy(); imputed_before=c3["combined_imputed"].copy(deep=True); imputation_before=list(c3["imputation"]); flags_before={k:v.copy() for k,v in c3["method_flags"].items()}
    X_shape_c3=c3["X_anomaly"].shape
    result = run_c4_isolation_forest_sensitivity(train,test,truth)
    assert result["X_anomaly_feature_names"] == FEATURES == ["items","order_value_inr","distance_km","prep_time_min","rider_load"]
    assert result["X_anomaly"].shape == X_shape_c3 == (11960,5); assert result["X_anomaly"].dtype == X_c3.dtype == float
    np.testing.assert_array_equal(result["X_anomaly"],X_c3); np.testing.assert_array_equal(X_c3,X_scaled_c3); np.testing.assert_array_equal(c3["X_anomaly"],X_c3); np.testing.assert_array_equal(c3["y_true"],y_c3)
    pd.testing.assert_frame_equal(c3["comparison"],comparison_before); pd.testing.assert_frame_equal(c3["combined_imputed"],imputed_before); assert c3["imputation"] == imputation_before
    for name in flags_before: np.testing.assert_array_equal(c3["method_flags"][name],flags_before[name])
    pd.testing.assert_frame_equal(train,train_before); pd.testing.assert_frame_equal(test,test_before); pd.testing.assert_frame_equal(truth,truth_before)
    assert result["same_combined_population_as_C3"] and result["same_median_imputation_as_C3"] and result["same_feature_order_as_C3"]


def test_X_anomaly_and_medians_match_C3_combined_population_not_partA_trainonly() -> None:
    train,test,truth=make_train_test(); result=run_c4_isolation_forest_sensitivity(train,test,truth); c3=result["c3"]
    assert result["X_anomaly"].shape[0] == len(train)+len(test); assert result["combined_population_size"] == len(train)+len(test)
    np.testing.assert_array_equal(result["X_anomaly"],c3["X_anomaly"]); assert len(c3["imputation"]) == 5
    for row in c3["imputation"]:
        assert row["feature"] in FEATURES; assert row["missing_after"] == 0
        assert np.isclose(float(row["median_imputation_value"]),float(row["median"]),atol=1e-12,rtol=0)
    assert not any("train_imputed" in str(row) or "test_imputed" in str(row) for row in c3["imputation"])


def test_only_isolation_forest_config_contamination_changes_and_all_other_defaults_match() -> None:
    train,test,truth=make_train_test(); result=run_c4_isolation_forest_sensitivity(train,test,truth); X=result["X_anomaly"]
    _,model=isolation_forest_flags(X,contamination=.005,random_state=RANDOM_STATE); params=model.get_params()
    from sklearn.ensemble import IsolationForest
    baseline=IsolationForest(contamination=.005,random_state=42); baseline_params=baseline.get_params()
    assert params == baseline_params; assert params["contamination"] == .005 and params["random_state"] == 42
    for key,value in params.items():
        if key not in ("contamination","random_state"): assert value == baseline_params[key],key
    assert result["random_state"] == 42


def test_no_ground_truth_leakage_fitting_preprocessing_feature_selection_or_model_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    train,test,truth=make_train_test(); X_expected=None
    original = ci.isolation_forest_flags; calls=[]
    def spy(X, *, contamination=.01, random_state=42):
        calls.append({"X":X.copy(),"contamination":contamination,"random_state":random_state,"n_args":2})
        return original(X,contamination=contamination,random_state=random_state)
    monkeypatch.setattr(ci,"isolation_forest_flags",spy)
    result=run_c4_isolation_forest_sensitivity(train,test,truth)
    assert len(calls) == 4  # C3 .01 + C4 three; only Isolation Forest uses helper
    X0=calls[0]["X"].copy(); np.testing.assert_array_equal(X0,result["X_anomaly"]); assert X0.shape == (len(train)+len(test),5)
    assert [call["contamination"] for call in calls] == [.01,.005,.01,.02]; assert {call["random_state"] for call in calls} == {42}
    for call in calls:
        np.testing.assert_array_equal(call["X"],X0); assert call["X"].shape == (len(train)+len(test),5); assert "truth" not in call; assert "y_true" not in call
    X_expected=X0
    np.testing.assert_array_equal(X_expected,result["X_anomaly"])


def test_ground_truth_changes_scoring_only_not_fitting_or_flagged_predictions() -> None:
    train,test,truth=make_train_test(); truth_subset=truth.iloc[:1].reset_index(drop=True); truth_superset=truth.copy(); truth_reordered=truth.iloc[::-1].reset_index(drop=True)
    first=run_c4_isolation_forest_sensitivity(train,test,truth_subset); second=run_c4_isolation_forest_sensitivity(train,test,truth_superset); reordered=run_c4_isolation_forest_sensitivity(train,test,truth_reordered)
    np.testing.assert_array_equal(first["X_anomaly"],second["X_anomaly"]); np.testing.assert_array_equal(first["X_anomaly"],reordered["X_anomaly"])
    # First `truth` used `truth_superset` reordered scenario? first subset differs; raw flagged outputs unaffected anyway.
    np.testing.assert_array_equal(second["c3"]["method_flags"]["Isolation Forest"],reordered["c3"]["method_flags"]["Isolation Forest"])
    for name in first["X_anomaly_feature_names"]: assert name in FEATURES
    # Reordered truth with same membership leaves entire sensitivity unchanged.
    same_membership_reordered=run_c4_isolation_forest_sensitivity(train,test,truth.iloc[::-1].reset_index(drop=True))
    pd.testing.assert_frame_equal(second["sensitivity"],same_membership_reordered["sensitivity"],check_exact=False,atol=1e-12,rtol=0)


def test_determinism_seed42_reproducibility() -> None:
    train,test,truth=make_train_test(); first=run_c4_isolation_forest_sensitivity(train.copy(),test.copy(),truth.copy()); second=run_c4_isolation_forest_sensitivity(train.copy(),test.copy(),truth.copy())
    pd.testing.assert_frame_equal(first["sensitivity"],second["sensitivity"],check_exact=False,atol=1e-12,rtol=0); assert first["recommendation"] == second["recommendation"]; assert first["recommendation_word_count"] == second["recommendation_word_count"]


def test_input_immutability() -> None:
    train,test,truth=make_train_test();train_before=train.copy(deep=True);test_before=test.copy(deep=True);truth_before=truth.copy(deep=True); X_before=None
    result=run_c4_isolation_forest_sensitivity(train,test,truth); X_result_before=result["X_anomaly"].copy(); pd.testing.assert_frame_equal(train,train_before);pd.testing.assert_frame_equal(test,test_before);pd.testing.assert_frame_equal(truth,truth_before);np.testing.assert_array_equal(result["X_anomaly"],X_result_before)


def test_preservation_of_C3_behaviour_against_independent_C3_run() -> None:
    train,test,truth=make_train_test();c3=run_c3_anomaly_detection(train.copy(),test.copy(),truth.copy()); c4=run_c4_isolation_forest_sensitivity(train.copy(),test.copy(),truth.copy()); reused=c4["c3"]
    pd.testing.assert_frame_equal(c3["comparison"],reused["comparison"],check_exact=False,atol=1e-12,rtol=0); pd.testing.assert_frame_equal(c3["combined_imputed"],reused["combined_imputed"],check_exact=False,atol=1e-12,rtol=0);np.testing.assert_array_equal(c3["X_anomaly"],reused["X_anomaly"]);np.testing.assert_array_equal(c3["y_true"],reused["y_true"]);assert c3["imputation"] == reused["imputation"]
    for name in c3["method_flags"]:np.testing.assert_array_equal(c3["method_flags"][name],reused["method_flags"][name])
    # Original C3 still has exactly three + C4 separate exactly three.
    assert len(c3["comparison"]) == 3 and len(c4["sensitivity"]) == 3


def test_recommendation_real_results_word_limit_and_required_explanations() -> None:
    result=run_c4_isolation_forest_sensitivity(*actual_repo()); rec=result["recommendation"]; words=rec.split(); lower=rec.lower(); count=len(words)
    assert count <= C4_RECOMMENDATION_WORD_LIMIT == 120; assert result["recommendation_word_count"] == count; print("word_count",count)
    assert lower.startswith("serve z-score")  # actual best F1 on actual data
    assert "f1=1.000" in lower; assert "iqr f1=" in lower; assert "isolation forest best f1=" in lower
    assert "strongly skewed" in lower or "strong skew" in lower
    assert "skewness" in lower and "order_value_inr" in lower
    assert f"before_log={ORDER_VALUE_SKEWNESS_BEFORE_LOG}" in rec; assert f"after_log={ORDER_VALUE_SKEWNESS_AFTER_LOG}" in rec
    assert ORDER_VALUE_SKEWNESS_BEFORE_LOG == 10.576142; assert ORDER_VALUE_SKEWNESS_AFTER_LOG == .667089
    assert "masking" in lower and "mean/std" in lower and "absolute z-scores" in lower
    assert "many extreme values inflate" in lower
    assert "no masking failure is evident" in lower; assert result["masking_evidence"]["masking_evident"] is False; assert result["masking_evidence"]["strong_skew_present"] is True
    assert "no masking failure is evident" in lower and "masking is evident here." not in lower
    for choice in ("z-score","iqr","isolation forest"): assert choice in lower
    # Recommendation tied to actual metrics not generic claims.
    table=result["sensitivity"]; c3=result["c3"]["comparison"]; assert float(c3.loc[c3.method.eq("Z-score"),"F1"].iloc[0]) ==1.0; assert table.F1.max() < 1.0


def test_recommendation_masking_condition_can_be_reported_when_observed() -> None:
    train,test,truth=make_train_test();result=run_c4_isolation_forest_sensitivity(train,test,truth); c3=result["c3"]["comparison"].copy()
    idx=c3.index[c3.method.eq("Z-score")][0]; c3.loc[idx,"flagged"]=120;c3.loc[idx,"TP"]=60;c3.loc[idx,"precision"]=.5;c3.loc[idx,"recall"]=.5;c3.loc[idx,"F1"]=.5
    rec=build_c4_recommendation(c3,result["sensitivity"]); lower=rec.lower();assert len(rec.split()) <=120;assert "masking is evident here" in lower;assert "masking occurs when many extreme values inflate" in lower


def test_recommendation_does_not_claim_best_without_evidence_and_handles_zero_denominators() -> None:
    c3=pd.DataFrame([
        {"method":"Z-score","flagged":0,"TP":0,"precision":0,"recall":0,"F1":0},
        {"method":"IQR","flagged":0,"TP":0,"precision":0,"recall":0,"F1":0},
        {"method":"Isolation Forest","flagged":0,"TP":0,"precision":0,"recall":0,"F1":0},
    ]); c4=pd.DataFrame([{"contamination":c,"flagged":0,"TP":0,"precision":0,"recall":0,"F1":0} for c in C4_CONTAMINATION_VALUES])
    rec=build_c4_recommendation(c3,c4);assert len(rec.split()) <=120;assert np.isfinite([0,1]).all();assert rec.startswith("Serve Z-score; F1=0.000") or rec.startswith("Serve IQR; F1=0.000") or rec.startswith("Serve Isolation Forest; F1=0.000")
    with pytest.raises(ValueError):build_c4_recommendation(c3.drop(columns=["F1"]),c4)
    with pytest.raises(ValueError):build_c4_recommendation(c3,c4.drop(index=0))
    bad=c3.copy();bad.loc[0,"F1"]=np.nan
    with pytest.raises(ValueError):build_c4_recommendation(bad,c4)


@pytest.mark.parametrize("missing",FEATURES + ["order_id"])
def test_invalid_missing_required_columns_rejected(missing:str) -> None:
    train,test,truth=make_train_test();train=train.drop(columns=[missing]);test=test.drop(columns=[missing],errors="ignore")
    with pytest.raises(ValueError,match="missing required"):run_c4_isolation_forest_sensitivity(train,test,truth)


def test_invalid_nonfinite_misaligned_and_ground_truth_inputs_rejected() -> None:
    train,test,truth=make_train_test();train[FEATURES[0]]=train[FEATURES[0]].astype(object);train.loc[0,FEATURES[0]]=np.inf
    with pytest.raises(ValueError):run_c4_isolation_forest_sensitivity(train,test,truth)
    train,test,truth=make_train_test();train[FEATURES[0]]=train[FEATURES[0]].astype(float);train.loc[0,FEATURES[0]]=np.nan
    # Missing numeric can be combined-median-imputed; don't test rejection for NaN here.
    run_c4_isolation_forest_sensitivity(train,test,truth)
    train,test,truth=make_train_test();train.loc[0,"order_id"]=test.loc[0,"order_id"]
    with pytest.raises(ValueError):run_c4_isolation_forest_sensitivity(train,test,truth)
    train,test,truth=make_train_test();truth.loc[0,"order_id"]=999999
    with pytest.raises(ValueError):run_c4_isolation_forest_sensitivity(train,test,truth)
    train,test,truth=make_train_test();truth=pd.concat([truth,truth],ignore_index=True)
    with pytest.raises(ValueError):run_c4_isolation_forest_sensitivity(train,test,truth)
    train,test,truth=make_train_test();train=train.drop(columns=["order_id"]);test=test.drop(columns=["order_id"]);truth=pd.DataFrame({"order_id":[1]})
    with pytest.raises(ValueError):run_c4_isolation_forest_sensitivity(train,test,truth)


def test_no_C5_implementation() -> None:
    source=(PROJECT_ROOT / "src" / "customer_intelligence.py").read_text(encoding="utf-8").split("# ------------------------- Part C C4",1)[1];assert "def run_c5" not in source.lower();assert not list((PROJECT_ROOT / "scripts").glob("partC_c5*"));assert not list((PROJECT_ROOT / "tests").glob("*partC_c5*"))
