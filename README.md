# Zomato Order Intelligence Platform

A reproducible synthetic-data capstone project for delivery ETA prediction, cancellation-risk detection, customer intelligence, and retrieval-grounded customer support. The project follows the capstone PDF as authoritative. It uses no real Zomato data, no paid APIs, no secrets, and no notebooks.

## What this project does

- **Business problem:** estimate delivery ETA, flag cancellation risk early, segment customers for operational decisions, and answer support-policy questions with guardrails.
- **Part A:** generates synthetic data, cleans/orders/validates it, imputes train-only, splits train/test, and produces a data audit report.
- **Part B:** trains/evaluates ETA regression and cancellation-risk models (including a neural challenger) using leak-free order-time features and saved pipelines.
- **Part C:** performs customer segmentation/profiling/anomaly detection and item-based restaurant recommendation.
- **Part D:** builds a local retrieval index over help-center policies and runs triage, retrieval evaluation, grounded answering, guardrails, and assistant evaluation.
- **Part E:** serves ETA/cancel/support through FastAPI, adds packaging/gates/logging-monitoring/drift/fairness artifacts, and documents responsible-AI decisions.

**Major inputs:** synthetic CSV/JSON files in `data/` (generated/raw + derived), saved model artifacts in `models/`, policy/help-center JSON, prompts in `prompts/`.
**Major outputs:** cleaned/split datasets, trained model artifacts, reports in `reports/`, verification evidence in `docs/verification_log.md`, JSONL runtime logs in `logs/` (gitignored), and a local FastAPI service.

## Repository structure (actual)

- `data/` ? generator (`generate_data.py`), generated raw files (`orders.csv`, `restaurants.csv`, `customers.csv`, `anomaly_truth.csv`, `interactions.csv`, `tickets.csv`, `help_center.json`, `golden_set.json`), derived Part A outputs (`train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`), and D4 OOS questions (`oos_questions.json`).
- `src/` ? reusable modules (`cleaning.py`, `features.py`, `models.py`, `sampling.py`, `evaluation.py`, `customer_intelligence.py`, `rag.py`, `fairness.py`).
- `models/` ? saved artifacts (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_mlp.pt`, `cancel_threshold.json`).
- `app/` ? FastAPI service (`main.py`) and support/triage/retrieval evaluation helpers.
- `guardrails/` ? input guard, output guard, harm policy.
- `mlops/` ? `pipeline_gates.py`, `monitoring.py`, `drift.py`.
- `scripts/` ? runnable Part A?E scripts (repro entry points).
- `tests/` ? pytest tests and `api_checks.py`.
- `reports/` ? Markdown/JSON report artifacts (Part A?D, Part E drift/responsible-AI, consolidated Part E).
- `docs/` ? checklists, model cards, decisions, privacy inventory, verification log.
- `prompts/` ? triage, RAG, judge, injection-check prompt templates.
- `logs/` ? runtime prediction logs (`predictions.jsonl`, gitignored; created at runtime).
- `chroma_store/` ? persisted Chroma retrieval index (gitignored; rebuilt by D2 script).

**Runtime/gitignored artifacts:** `logs/predictions.jsonl` and `chroma_store/` are intentionally gitignored. Rebuild the retrieval index with `python scripts/partD_build_index.py`. Prediction logs are recreated automatically by API prediction requests.

## Environment and setup

- Python 3.11/3.12 compatible project (developed/verified on Windows with Python 3.11).
- No external paid API or credentials required. Part D/E support uses local TF-IDF retrieval + deterministic stub logic (no hosted LLM).
- Install pinned dependencies from repo root:

```powershell
python -m pip install -r requirements.txt
```

## Exact reproduction commands (run from repository root)

Use `PYTHONPATH=.` for module-script commands where shown. Commands that regenerate files overwrite their target outputs; do not rerun destructive regeneration unless intended.

### Part A ? data generation / cleaning / audit
| Command | Purpose | Actual/verified result |
|---|---|---|
| `python data/generate_data.py` | Regenerate synthetic raw data (seed 2026; overwrites generated data files in `data/`) | Prints: `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400` / `cancel rate (clean): 0.0653 | restaurants 240 | customers 1800` / `interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16` |
| `$env:PYTHONPATH='.'; python scripts/partA_clean_and_audit.py` | Clean/audit/split/impute Part A (overwrites derived train/test/imputed outputs) | Ends with: `cleaned row count: 11960` / `Part A VERIFIED` / `train rows 9568 test rows 2392` |

### Part B ? predictive modelling (retraining scripts; overwrite model/report artifacts)
| Command | Purpose | Actual/verified result |
|---|---|---|
| `$env:PYTHONPATH='.'; python scripts/partB_eta_regression.py` | ETA baseline/linear/KNN checks | Prints training mean baseline RMSE and model CV/validation RMSE table (see `reports/partB_eta_model.md`). |
| `$env:PYTHONPATH='.'; python scripts/partB_eta_regularisation.py` | Ridge/Lasso/ElasticNet + rank check | Prints regularization comparison and full-rank check (see report). |
| `$env:PYTHONPATH='.'; python scripts/partB_eta_trees.py` | Random Forest ETA | Prints RF metrics/feature importances. |
| `$env:PYTHONPATH='.'; python scripts/partB_eta_xgboost.py` | XGBoost ETA | Prints XGBoost metrics/early-stopping evidence. |
| `$env:PYTHONPATH='.'; python scripts/partB_eta_m5_lasso_grid.py` | Lasso grid (CV-selected) | Prints CV-selected alpha and writes experiment rows. |
| `$env:PYTHONPATH='.'; python scripts/partB_eta_m5_xgboost.py` | XGBoost randomized search | Prints sampled CV results / best params. |
| `$env:PYTHONPATH='.'; python scripts/partB_eta_finalize.py` | Final ETA selection + save artifact | Prints final test metrics and saves `models/eta_pipeline.joblib`. |
| `$env:PYTHONPATH='.'; python scripts/partB_cancel.py` | Cancellation model comparison/threshold/artefact | Prints CV table, selected threshold/model, and saves cancel artefacts. |
| `$env:PYTHONPATH='.'; python scripts/partB_neural.py` | Neural challenger comparison | Prints MLP vs logistic comparison; saves `models/cancel_mlp.pt`. |

> Part B scripts are reproducible but computationally heavier and may overwrite saved model artifacts/reports. Use verification log and `reports/partB_*.md` for recorded measured results.

### Part C ? customer intelligence
| Command | Purpose | Actual/verified result |
|---|---|---|
| `python -m scripts.partC_c1_segmentation` | KMeans selection (K=2..7) | Prints WCSS/Dunn table and selected K=3. |
| `python -m scripts.partC_c2_profiles` | Segment profiles + PCA | Prints segment profile table and PCA variance/centroids. |
| `python -m scripts.partC_c3_anomaly` | Z-score/IQR/IF anomaly evaluation | Prints anomaly metrics vs `anomaly_truth.csv`. |
| `python -m scripts.partC_c4_sensitivity` | Isolation Forest contamination sensitivity | Prints 0.005/0.01/0.02 comparison. |
| `python -m scripts.partC_c5_recommendations` | Item-based CF evaluation/recommendations | Prints sparsity and RMSE comparison (`global-mean` vs `item-based`) and top-5 recommendations. |

### Part D ? retrieval/support/guardrails

Part D D2 builds a persistent TF-IDF Chroma retrieval index (`chroma_store/`, gitignored) over `data/help_center.json`.
| Command | Purpose | Actual/verified result |
|---|---|---|
| `python -m scripts.partD_build_index` (or `python scripts/partD_build_index.py`) | Rebuild Chroma retrieval index (recreates `chroma_store/`) | Prints collection/count/backend/dimension and sample query result (top `ZPOL-RF-02`). |
| `python -m scripts.partD_d1_triage` | Ticket triage prompt evaluation (stub) | Prints accuracy/invalid-output/per-class metrics (deterministic stub disclosed). |
| `python -m scripts.partD_d3_retrieval` | Retrieval strategy comparison | Prints dense/BM25/hybrid/hybrid+CE metrics table. |
| `python scripts/partD_d4_grounded_answers.py --report reports/d4_grounded_answers_report.md --json-out reports/d4_grounded_answers_summary.json` | Grounded answer + threshold sweep | Prints/records threshold sweep and selected threshold (measured 0.25). |
| `python scripts/partD_d5_guardrails.py` | Guardrail evaluation | Writes `reports/d5_guardrails_report.md` + summary JSON. |
| `$env:PYTHONPATH='.'; python -m scripts.partD_d6_evaluation` | Assistant evaluation (deterministic judge stub) | Writes D6 evaluation report/summary/worksheet artifacts. |

### Part E ? serving, gates, monitoring, drift, fairness
| Command | Purpose | Actual/verified result |
|---|---|---|
| `python tests/api_checks.py` | API acceptance checks (FastAPI TestClient) | Prints per-endpoint checks and ends with `API_CHECKS_PASS`. |
| `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000` | Run API locally | Serves API; `GET /health` returns `{"status":"ok"}` (verified). |
| `python mlops/pipeline_gates.py --train-csv data/train.csv --test-csv data/test.csv` | Run release gates | Prints per-gate PASS/FAIL and overall status; verified passing run exits 0. |
| `python scripts/partE_e4_monitoring_demo.py` | 200-request monitoring demo (temp log) | Prints JSON summary with 200 requests, P50/P95/P99 latency, 20 sample JSON lines. |
| `python scripts/partE_e5_drift.py` | Drift report (no dataset mutation) | Prints KS/PSI/bin counts and shifted-dataset verification; JSON report included. |
| `python scripts/partE_e6_fairness.py` | Fairness/oversight report (read-only) | Prints JSON with per-city table, aggregate fairness, and 3-band oversight volumes. |

### Tests / checks
| Command | Purpose | Actual/verified result |
|---|---|---|
| `python -m pytest -q` | Full test suite | Verified: `553 passed, 1 warning` (existing sklearn unknown-category warning in `tests/test_preprocessing.py`). |
| `python -m compileall -q src app guardrails scripts tests mlops` | Bytecode compile check | Exit code 0. |

## Free-path implementation choices (actual)

- **Local/stubbed components:** No paid/external LLM API. D1 triage uses a deterministic keyword-rule stub (disclosed). D4 answer generation uses a deterministic stub returning top retrieved policy text verbatim. D6 judge uses a deterministic overlap stub (`deterministic_overlap_stub_v1`), not semantic LLM judgment.
- **Embeddings/retrieval:** D2 uses TF-IDF (scikit-learn) as the permitted fallback, not a sentence-transformer embedding model. ChromaDB persistent collection (`zomato_help_center`, cosine) stores TF-IDF vectors; D3 compares dense TF-IDF, BM25, hybrid RRF (k=60), and hybrid+CE (CE unavailable, identical to hybrid).
- **Fallbacks:** support endpoint returns refusal when Chroma store unavailable; validation failures (422) are counted/logged as safe error records without request payloads.
- **Docker:** `Dockerfile` and `.dockerignore` exist; Docker build/run was **not verified** because Docker was unavailable in this environment. Local Uvicorn `/health` was verified.
- **CPU/Python:** CPU-compatible; torch CPU wheel specified for Docker. No GPU/CUDA required.
- **Limitations:** synthetic data only; stubbed D1/D4/D6 are not LLM-quality semantic systems; fairness metrics have small per-city positive counts; drift/latency values are environment-specific.

## API startup instructions (new engineer)

1. **Prereqs:** Python 3.11+ (3.11 verified), repo root working directory.
2. **Install deps:** `python -m pip install -r requirements.txt`
3. **(Optional) rebuild retrieval index if `chroma_store/` missing:** `python scripts/partD_build_index.py`
4. **Start API:** `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`
5. **Verify health:** `GET http://127.0.0.1:8000/health` -> `{"status":"ok"}`
6. **Inspect info:** `GET http://127.0.0.1:8000/info` (model names/versions/features).
7. **Call endpoints:**
   - `POST /predict/eta` JSON body (raw order fields): `order_id, customer_id, restaurant_id, order_ts, city, items, order_value_inr, distance_km, prep_time_min, rider_load, weather, payment_mode, promo_used` -> `{"eta_minutes": ..., "model_version": ...}`
   - `POST /predict/cancel-risk` same raw order body -> `{"cancel_probability": ..., "flag": 0|1, "threshold": ..., "model_version": ...}`
   - `POST /support/ask` body `{"question":"..."}` -> `{"answer": ..., "refused": bool, "sources": [...], "guardrail_decisions": {...}}`
8. **Run API checks:** `python tests/api_checks.py` (expects `API_CHECKS_PASS`).
9. **Missing Chroma store behavior:** API still starts; `/predict/eta` and `/predict/cancel-risk` remain available; `/support/ask` returns the existing refusal with `refused=true` and no successful retrieval claimed.

## Limitations and responsible use

- **Models:** synthetic-data models; not production-calibrated for real Zomato operations. ETA uncertainty is higher for missing-distance/long-distance/Pune segments.
- **Fairness:** selection ratio below 0.80 was flagged in test evaluation, but per-city positives are small (25?41); monitor before actioning.
- **Privacy/logging:** prediction logs exclude raw request bodies, PII, questions, and policy text; IDs not logged. Pseudonymisation is not anonymisation.
- **Human oversight:** cancellation-risk scores are prioritization signals only; no automatic punitive action. Use 3-band policy (no action / proactive confirmation / human support call).
- **Drift/gates:** use `mlops/pipeline_gates.py` before release and `scripts/partE_e5_drift.py` for drift checks; retrain/review on significant drift.
- **Support assistant:** deterministic retrieval stub; can refuse or miss paraphrases; answers are policy-grounded only when retrieval/guards pass.

## Reports and evidence

- Part A: `reports/partA_data_audit.md`
- Part B: `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md`
- Part C: `reports/partC_customer_intelligence.md`
- Part D: `reports/partD_support_assistant.md` and D4?D6 report artifacts
- Part E: `reports/partE_drift_detection.md`, `reports/partE_responsible_ai.md`, `reports/partE_serving_and_responsible_ai.md`
- Verification log: `docs/verification_log.md`
