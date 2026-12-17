"""Focused tests for Part E Task 3 release gates."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from mlops.pipeline_gates import (
    DEFAULT_CANCEL_MODEL,
    DEFAULT_CANCEL_THRESHOLD,
    DEFAULT_ETA_MODEL,
    DEFAULT_TEST_CSV,
    DEFAULT_TRAIN_CSV,
    MINORITY_SHARE_NOTE,
    run_all_gates,
    run_data_quality_gate,
    run_model_gate,
    run_output_gate,
)


def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    df.to_csv(path, index=False)
    return path


def test_data_quality_gate_passes_on_real_training_data():
    result = run_data_quality_gate(DEFAULT_TRAIN_CSV, eta_model_path=DEFAULT_ETA_MODEL)
    assert result.passed is True
    assert any("no missing/NaN values after pipeline imputation" in r for r in result.reasons)
    assert any("raw model feature count is exactly 20" in r for r in result.reasons)
    assert any("transformed feature count is exactly 32" in r for r in result.reasons)
    assert any("cancelled target is binary" in r for r in result.reasons)
    assert any("no constant model features detected" in r for r in result.reasons)


def test_data_quality_gate_fails_on_constant_feature_copy(tmp_path: Path):
    df = pd.read_csv(DEFAULT_TRAIN_CSV)
    # Make one real model feature column constant; this keeps schema valid but breaks quality.
    df["promo_used"] = 0
    bad_csv = _write_csv(df, tmp_path / "train_constant_promo.csv")

    result = run_data_quality_gate(bad_csv, eta_model_path=DEFAULT_ETA_MODEL)

    assert result.passed is False
    assert result.details["constant_model_features"] == ["promo_used"]
    assert any("constant model feature(s) detected: ['promo_used']" in r for r in result.reasons)


def test_data_quality_gate_minority_share_is_configurable(tmp_path: Path):
    df = pd.read_csv(DEFAULT_TRAIN_CSV)
    csv = _write_csv(df, tmp_path / "train.csv")
    strict = run_data_quality_gate(csv, eta_model_path=DEFAULT_ETA_MODEL, min_minority_share=0.10)
    relaxed = run_data_quality_gate(csv, eta_model_path=DEFAULT_ETA_MODEL, min_minority_share=0.05)
    assert strict.passed is False
    assert any("minority-class share" in r and "below configured minimum" in r for r in strict.reasons)
    assert relaxed.passed is True
    assert "configurable and relaxed" in MINORITY_SHARE_NOTE


def test_model_gate_passes_on_real_artifacts():
    result = run_model_gate(DEFAULT_TRAIN_CSV, DEFAULT_TEST_CSV)
    assert result.passed is True
    assert result.details["eta_improvement_fraction"] >= 0.30
    assert result.details["cancel_pr_auc"] >= 2 * result.details["positive_rate"]
    assert result.details["nan_probability_count"] == 0


def test_model_gate_fails_when_cancel_probabilities_contain_nan(tmp_path: Path, monkeypatch):
    class NanProbModel:
        def predict_proba(self, X):
            n = len(X)
            probs = np.zeros((n, 2), dtype=float)
            probs[:, 1] = 0.1
            probs[0, 1] = np.nan
            probs[:, 0] = 1 - np.nan_to_num(probs[:, 1])
            return probs

    real_load = joblib.load

    def fake_load(path):
        p = Path(path)
        if p.name == "cancel_pipeline.joblib":
            return NanProbModel()
        return real_load(path)

    monkeypatch.setattr("mlops.pipeline_gates.joblib.load", fake_load)
    result = run_model_gate(DEFAULT_TRAIN_CSV, DEFAULT_TEST_CSV)
    assert result.passed is False
    assert any("predicted probabilities contain NaN" in r for r in result.reasons)


def test_output_gate_passes_on_real_artifacts():
    result = run_output_gate(DEFAULT_TEST_CSV)
    assert result.passed is True
    assert result.details["eta_non_positive_count"] == 0
    assert result.details["cancel_label_unique_values"] == [0, 1] or set(result.details["cancel_label_unique_values"]).issubset({0, 1})


def test_output_gate_fails_for_non_positive_eta(tmp_path: Path, monkeypatch):
    class BadEtaModel:
        def predict(self, X):
            preds = np.ones(len(X), dtype=float)
            preds[0] = 0.0
            return preds

    real_load = joblib.load

    def fake_load(path):
        p = Path(path)
        if p.name == "eta_pipeline.joblib":
            return BadEtaModel()
        return real_load(path)

    monkeypatch.setattr("mlops.pipeline_gates.joblib.load", fake_load)
    result = run_output_gate(DEFAULT_TEST_CSV)
    assert result.passed is False
    assert any("ETA predictions contain" in r and "non-positive" in r for r in result.reasons)


def test_output_gate_reports_binary_label_contract(tmp_path: Path):
    # Real gate should report binary 0/1 labels from thresholded probabilities.
    result = run_output_gate(DEFAULT_TEST_CSV)
    assert result.passed is True
    assert set(result.details["cancel_label_unique_values"]).issubset({0, 1})
    assert any("cancel-risk labels are only 0 or 1" in r for r in result.reasons)


def test_run_all_gates_returns_exit_code_0_on_pass():
    report = run_all_gates()
    assert report["passed"] is True
    assert report["exit_code"] == 0
    assert [g["name"] for g in report["gates"]] == ["data_quality", "model_quality", "output_contract"]
