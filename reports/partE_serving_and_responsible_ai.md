# Part E ? Serving and Responsible AI (Consolidated)

This report consolidates verified E1?E6 evidence. Authoritative details remain in `docs/verification_log.md` and the referenced Part E reports.

## E1 ? FastAPI serving layer
- `app/main.py` exposes `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.
- Saved pipelines (`models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`) are loaded once at startup; both start with `build_features` (training-serving feature parity).
- Pydantic request validation rejects invalid bodies (e.g. `items=0` -> 422). ETA/cancel responses return model versions and required fields.
- `/support/ask` applies Part D input guard -> retrieval -> similarity threshold guard -> output guard. If Chroma index is unavailable (gitignored store missing), service starts and `/support/ask` returns the existing refusal with `refused=true` (no successful retrieval claimed).
- Verification: `python tests/api_checks.py` passes (200s, 422 invalid body, ETA/cancel parity max abs diff 0.000e+00 on 5 valid test rows, injection refused).

## E2 ? Packaging
- `requirements.txt` pinned (includes FastAPI/pydantic/uvicorn/httpx/sklearn/pandas/numpy/joblib/chromadb/torch/pytest etc.). CPU torch install in Docker uses `--extra-index-url https://download.pytorch.org/whl/cpu`.
- `.gitignore` excludes caches/venvs, `chroma_store/`, `logs/predictions.jsonl`/logs, and runtime noise. `.dockerignore` excludes build-unneeded artifacts while keeping runtime code/models/data/prompts.
- `Dockerfile`: `python:3.11-slim`, workdir, copy/install requirements first (layer cache), copy runtime assets, run `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- Docker runtime evidence: Docker not installed in this environment (`docker` command unavailable). Local Uvicorn alternative verified: `GET /health` returned `200 {"status":"ok"}`. No Docker build/run was claimed.

## E3 ? Release gates
- `mlops/pipeline_gates.py` implements data/model/output gates with pass/fail reasons and non-zero exit on failure.
- Data gate (`data/train.csv`): no missing/NaN after pipeline imputation, raw model feature count 20, transformed feature count 32, binary cancelled 0/1, no constant model feature, minority-class share >= configurable minimum (default 0.05).
- Model gate: ETA RMSE improvement >= 30% vs train-mean baseline; cancel PR-AUC >= 2x positive rate; no NaN probabilities.
- Output gate: cancel labels only 0/1; ETA predictions all positive.
- Actual runs: passing run exit 0 (ETA improvement 66.732157%, PR-AUC 0.338819 >= 0.131271). Deliberate failing run (temporary copy with constant `promo_used`, outside repo; no dataset modified) exit 1 with named reason `constant model feature(s) detected: ['promo_used']`.
- 5% minority-share threshold is configurable/relaxed because cancellation is rare (~6.5%) so the floor catches degenerate collapse while allowing justified rarity-aware thresholds.

## E4 ? Structured logging and monitoring
- `mlops/monitoring.py` provides thread-safe request/error counters, rolling cancel-flag gauge (last 100 cancel predictions), latency distribution (count/P50/P95/P99, linear interpolation), and reset. JSONL logs written to `logs/predictions.jsonl` (gitignored).
- Every successful prediction request logs one JSON line: timestamp (ISO 8601 UTC), model_version, endpoint, safe prediction summary, confidence, latency_ms. No raw bodies, questions, policy text, IDs/PII, or secrets.
- Confidence: ETA `null` (no calibrated regression confidence); cancel = actual predicted cancellation probability; support = top dense retrieval similarity when available else `null`.
- 422 validation failures for prediction endpoints are counted as request+error and logged as safe error records (prediction/confidence null, no payload) while preserving 422 response behavior.
- 200-request TestClient demo (temp log, reset): 200/200 status 200, 200 JSON lines, 0 errors, 0 sensitive issues; cancel 80 (15 flagged, gauge 0.1875 over available window); latency P50 166.439ms, P95 289.979ms, P99 334.365ms. P99 matters because tail latency drives timeouts/SLA breaches hidden by averages.

## E5 ? Drift detection
- `mlops/drift.py` / `scripts/partE_e5_drift.py` compare `data/train.csv` reference vs `data/test.csv` and a deterministic shifted copy of test (seed 42). Original datasets unchanged.
- Numeric KS+PSI for 6 inputs (items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used); missing numeric values ignored; 10 reference-quantile bins with duplicate-edge drop; empty-bin epsilon 1e-4; PSI formula `sum((actual-expected)*ln(actual/expected))`. Weather categorical PSI over clear/rain/heavy_rain/missing.
- Actual: train missing weather 193/9568, test 46/2392. Shift: heavy_rain 184->598 (target 598, relabelled 414, 25%) and distance_km +4 for non-missing rows.
- Results: original comparison all no drift (max PSI 0.003085; promo_used 1 bin PSI 0; weather PSI 0.000682). Shifted comparison shows distance_km significant drift (KS 0.617845, PSI 4.889613) and weather significant drift (PSI 0.232559); others no drift.
- All 6 monitored numeric inputs are model features per Part B leakage register (prep_time_min/rider_load kept as order-time features).
- Details: `reports/partE_drift_detection.md`.

## E6 ? Responsible AI
- Fairness (cancel-risk, threshold 0.13, original test set): per-city table for all 5 cities reported with selection rate/TPR/FPR/precision and counts. Aggregates: demographic parity diff 0.059048, equal-opportunity diff 0.196447, selection ratio 0.643678 (<0.80 flagged). Small per-city positives (25-41) mean uncertainty is high; not proof of unfairness.
- Privacy: `docs/privacy_inventory.md` classifies every column/key of 6 generated CSVs and 2 generated JSONs; prediction logs store no raw IDs/bodies/questions/policy text; pseudonymisation/anonymisation defined.
- Documentation: `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, `docs/decisions.md` (decision records + risk register).
- Human oversight: 3 bands derived from Part B OOF cost sweep (0.13 min-cost boundary, 0.30 higher-precision boundary). Expected per 1,000 orders (test distribution): no action 870.40, proactive confirmation 96.99, human support call 32.61. Automated scores support prioritization only.
- Details: `reports/partE_responsible_ai.md`.

## Verification summary
- `python tests/api_checks.py` -> API_CHECKS_PASS
- `python -m pytest tests/test_drift_e5.py -q` -> 9 passed
- `python -m pytest tests/test_fairness_e6.py -q` -> 5 passed
- `python -m pytest -q` -> 553 passed, 1 warning (existing sklearn unknown-category warning in `tests/test_preprocessing.py`)
- `python -m compileall -q src app guardrails scripts tests mlops` -> exit 0
- `git diff --check -- . ':(exclude)docs/progress_checklist.md'` -> exit 0
- Docker build/run not verified (Docker unavailable); local `/health` verified.
