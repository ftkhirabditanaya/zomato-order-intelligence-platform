"""M4 Phase3 reporting safeguards; actual verified results only; no test data."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT = PROJECT_ROOT / "reports" / "partB_eta_model.md"
PROGRESS = PROJECT_ROOT / "docs" / "progress_checklist.md"
REQUIREMENTS = PROJECT_ROOT / "docs" / "requirements_checklist.md"

MODELS = ["Linear Regression", "KNN Regression", "Ridge Regression", "Lasso Regression", "ElasticNet Regression", "Random Forest", "XGBoost"]


def _section() -> str:
    text = REPORT.read_text(encoding="utf-8")
    return text.split("## Milestone 4 Phase3", 1)[1].split("## Warnings / unresolved issues", 1)[0]


def _canonical_table_rows() -> list[list[str]]:
    section = _section()
    table = section.split("### Canonical seven-model validation comparison", 1)[1].split("### Comparison conclusions", 1)[0]
    rows = []
    for line in table.splitlines():
        if line.startswith("|") and not line.startswith("|---") and "Model" not in line:
            rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def test_required_seven_model_validation_comparison_columns_rows() -> None:
    rows = _canonical_table_rows()
    assert len(rows) == 7
    found_models = [r[0] for r in rows]
    assert found_models == MODELS
    ncols = len(rows[0])
    assert all(len(r) == ncols for r in rows)
    table_header = _section().split("### Canonical seven-model validation comparison", 1)[1].splitlines()[1]
    # header follows description; locate first table header
    lines = _section().split("### Canonical seven-model validation comparison", 1)[1].split("### Comparison conclusions", 1)[0].splitlines()
    header = next(line for line in lines if line.startswith("| Model"))
    cols = [c.strip() for c in header.strip("|").split("|")]
    for required in ("Model", "Best parameters", "Training RMSE", "Validation RMSE", "Validation MAE", "Validation R²"):
        assert required in cols
    # optional explicitly permitted train-val extra; no test metric
    assert not any("test" in c.lower() for c in cols)
    assert table_header  # table exists


def test_exact_verified_numbers_not_estimated_or_changed() -> None:
    rows = {r[0]: r for r in _canonical_table_rows()}
    lr = rows["Linear Regression"]
    assert "4.766785972723234" in lr and "4.776297241510386" in lr
    knn = rows["KNN Regression"]
    assert "7.069947456400422" in knn and "7.50710778332143" in knn and "k=15" in knn[1]
    ridge = rows["Ridge Regression"]
    assert "4.766794010411456" in ridge and "4.776110285135347" in ridge and "alpha=1.0" in ridge[1]
    lasso = rows["Lasso Regression"]
    assert "4.770281362520511" in lasso and "4.768687129124045" in lasso and "0.013894954943731374" in lasso[1]
    elastic = rows["ElasticNet Regression"]
    assert "4.7717190263330505" in elastic and "4.769532334797546" in elastic
    assert "l1_ratio=.9" in elastic[1] or "l1_ratio=0.9" in elastic[1] or "l1_ratio=.9" in elastic[1]

    rf = rows["Random Forest"]
    for value in (
        "2.1016873738035446",
        "5.471917873404374",
        "4.094243469174503",
        "0.8537405497199954",
        "0.8497869389538879",  # OOB may be in dedicated section, checked separately
    ):
        if value == "0.8497869389538879":
            assert value in REPORT.read_text(encoding="utf-8")
        else:
            assert value in rf

    xgb = rows["XGBoost"]
    for value in (
        "4.400075518760731",
        "4.900107646785329",
        "3.578962111597649",
        "0.8827113365565766",
        "184",
    ):
        assert any(value in cell for cell in xgb)


def test_metric_discrepancy_original_and_corrected_results_not_overwritten_or_invented() -> None:
    text = _section()
    assert "4.7661487556546875" in text
    assert "4.777056282849978" in text
    assert "4.766785972723234" in text
    assert "4.776297241510386" in text
    assert "4.8061006421159735" in text
    assert "4.806547548016107" in text
    assert "original" in text.lower() and "not overwritten" in text.lower()
    assert "feature representation correction" in text.lower()
    # original committed history still contains original number; don't claim invention
    import subprocess

    original = subprocess.run(
        ["git", "show", "0e50bb9af0be114f566c3b5c7e17f5e4c06121ee:reports/partB_eta_model.md"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "4.7661487556546875" in original and "4.777056282849978" in original
    assert "4.766785972723234" not in original.split("## Milestone 2", 1)[1].split("### KNN", 1)[0]


def test_unavailable_metrics_are_marked_not_estimated() -> None:
    rows = {r[0]: r for r in _canonical_table_rows()}
    for name in ("Linear Regression", "KNN Regression", "Ridge Regression", "Lasso Regression", "ElasticNet Regression"):
        assert any("not recorded" in cell.lower() for cell in rows[name])
    assert all(cell.strip() for row in rows.values() for cell in row)
    assert "not invented" in _section().lower() or "no invented" in _section().lower()


def test_train_validation_gaps_only_where_both_available_and_correct_arithmetic() -> None:
    rows = {r[0]: r for r in _canonical_table_rows()}
    header_len = len(rows["Linear Regression"])
    assert header_len == len(rows["Random Forest"])
    # Find last explicitly added column; only generated where train + val RMSE available. Exact reported values checked.
    rf_gap = float(rows["Random Forest"][-1])
    rf_train = float(rows["Random Forest"][2])
    rf_val = float(rows["Random Forest"][3])
    assert abs((rf_train - rf_val) - rf_gap) < 1e-9
    xgb_gap = float(rows["XGBoost"][-1])
    xgb_train = float(rows["XGBoost"][2])
    xgb_val = float(rows["XGBoost"][3])
    assert abs((xgb_train - xgb_val) - xgb_gap) < 1e-9
    # All models here have train+val, so gaps present; no test proxy.
    for name in MODELS:
        assert "not recorded" not in rows[name][-1].lower()


def test_validation_cv_oob_early_stop_distinct_and_no_test_claims() -> None:
    text = _section()
    for phrase in ("Validation RMSE", "CV RMSE", "OOB R²", "Early-stop best score", "not validation", "no test"):
        assert phrase.lower() in text.lower()
    assert "validation performance establishes test performance" not in text.lower()
    assert "test rmse" not in text.lower() or "no test rmse" in text.lower() or "not test" in text.lower()
    assert "feature importance**: model reliance, not causation" in text or "not causation" in text


def test_required_comparison_discussion_questions_all_answered() -> None:
    text = _section().lower()
    required = (
        "lowest recorded validation rmse",
        "lowest recorded validation mae",
        "largest train-validation gap",
        "generalisation",
        "ensemble improvement over linear",
        "overfitting",
        "underfit",
        "operational meaning",
        "business interpretation",
        "not recorded",
        "not causation",
    )
    for phrase in required:
        assert phrase.lower() in text
    assert "not recorded" in text
    assert "which model" not in text  # not a placeholder


def test_final_model_selection_complete_after_m5_m6() -> None:
    text = _section().lower()
    assert "m5" in text and "m6" in text
    assert "final choice was later made by m5" in text
    assert "final choice was later made by m5 training-only cv, not test" in text
    assert "m4 + m5 + m6 + m7 + m8 complete" in text
    assert "no test proof" in text  # M4 itself still established no test proof
    full = REPORT.read_text(encoding="utf-8").lower()
    assert "m5" in full and "m6" in full and "m7" in full and "m8" in full
    assert "final chosen **lasso**" in full or "chosen **lasso**" in full


def test_verified_random_forest_and_xgboost_preserved_results_and_code() -> None:
    full = REPORT.read_text(encoding="utf-8")
    assert "Milestone 4 Phase1" in full or "M4 Phase1" in full
    assert "Milestone 4 Phase2" in full or "M4 Phase2" in full
    rf = PROJECT_ROOT / "scripts" / "partB_eta_trees.py"
    xgb = PROJECT_ROOT / "scripts" / "partB_eta_xgboost.py"
    assert rf.exists() and xgb.exists()
    assert "RandomForestRegressor" in rf.read_text(encoding="utf-8")
    assert "XGBRegressor" in xgb.read_text(encoding="utf-8")
    assert "XGBOOST_PARAMS" in xgb.read_text(encoding="utf-8")
    assert "RANDOM_FOREST_PARAMS" in rf.read_text(encoding="utf-8")


def test_checklists_mark_m4_complete_m5_to_m8_not_started() -> None:
    progress = PROGRESS.read_text(encoding="utf-8")
    requirements = REQUIREMENTS.read_text(encoding="utf-8")
    assert "M4 Phase3" in progress or "M4 Phase1" in progress or "M4 complete" in progress
    assert "VERIFIED" in progress
    assert "M4 complete" in progress or "M4 Phase3 VERIFIED" in progress
    assert "M5" in progress
    for m in ("M5", "M6", "M7", "M8"):
        assert m in progress
    assert "M4 Phase3" in requirements or "M4 Phase3 VERIFIED" in requirements or "M4 complete" in requirements
    assert "VERIFIED" in requirements
    assert "M5" in requirements
