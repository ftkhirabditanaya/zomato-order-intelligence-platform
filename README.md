# Zomato Order Intelligence Platform

A synthetic, CPU-only capstone project that simulates a food-delivery intelligence workflow: clean and audit order data, predict delivery ETA and cancellation risk, analyze customers, and answer support questions through a guarded retrieval assistant. No real Zomato data, paid APIs, secrets, or notebooks are used.

## Project highlights

| Part | Focus | Key deliverables |
|---|---|---|
| A | Data foundation | Deterministic generator (seed 2026), cleaning/audit, train/test split (seed 42, stratified), imputed datasets, stats report |
| B | Predictive modelling | ETA Lasso pipeline (test RMSE 4.907 min, 66.73% below baseline) + cancellation logistic pipeline (PR-AUC 0.339, threshold 0.13) + PyTorch MLP challenger |
| C | Customer intelligence | KMeans segmentation (K=2..7, selected K=3), PCA profiles, Z/IQR/Isolation Forest anomalies (0.005/0.01/0.02), item-based recommendations |
| D | Support assistant | Zero/few-shot triage (deterministic stub), TF-IDF Chroma retrieval, dense/BM25/hybrid RRF comparison, grounded answers + guardrails + evaluation |
| E | Serving and MLOps | FastAPI endpoints + validation, release gates, JSONL monitoring (P50/P95/P99), drift/fairness audits, model cards and responsible-AI docs |

## Repository structure

```text
data/         generator, raw CSV/JSON data, derived train/test/imputed files
src/          reusable cleaning, feature, sampling, customer-intelligence, RAG/fairness modules
scripts/      runnable Part A-E entry points
models/       saved ETA/cancel pipelines, MLP checkpoint, threshold JSON
app/          FastAPI service + retrieval/triage/grounded-answer helpers
guardrails/   input guard, output guard, harm policy
mlops/        release gates, monitoring, drift utilities
tests/        pytest suite and API checks
reports/      Part A-E Markdown/JSON evidence reports
docs/         model cards, decisions, privacy inventory, verification log
prompts/      triage, RAG, judge, injection-check prompt templates
experiments/  experiment log (experiment_log.csv)
```

Runtime artifacts `logs/` (prediction JSONL) and `chroma_store/` (Chroma index) are gitignored and recreated/rebuilt at runtime.

## Data dictionary

`orders.csv` (generated; cleaned/split downstream):

| Column | Description |
|---|---|
| `order_id` | Unique order identifier |
| `customer_id` | Customer identifier (joins `customers.csv`) |
| `restaurant_id` | Restaurant identifier (joins `restaurants.csv`) |
| `order_ts` | Order timestamp (`YYYY-MM-DD HH:MM`) |
| `city` | Delivery city |
| `items` | Number of items in order |
| `order_value_inr` | Order value in INR (dirty strings/negatives cleaned in Part A) |
| `distance_km` | Delivery distance in km (impossible negatives handled) |
| `prep_time_min` | Restaurant preparation time in minutes |
| `rider_load` | Rider workload at order time |
| `weather` | Weather condition (`clear`/`rain`/`heavy_rain`, with missing values) |
| `payment_mode` | Payment method (`upi`/`card`/`cod`/`wallet`) |
| `promo_used` | Whether promo was used (0/1) |
| `delivery_time_min` | Actual delivery time in minutes (ETA target) |
| `cancelled` | Cancellation label (0/1; stratification/risk target) |
| `refund_issued` | Refund issued flag (0/1; leakage-prone post-outcome field) |

Other generated files (one line each):
- `restaurants.csv`: restaurant master data (`restaurant_id`, cuisine, rating, avg_prep_min, price_tier).
- `customers.csv`: customer master data (`customer_id`, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share).
- `interactions.csv`: user-restaurant rating interactions (`user_id`, `restaurant_id`, `rating`) for recommendation evaluation.
- `tickets.csv`: support tickets (`ticket_id`, text, category) for triage experiments.
- `help_center.json`: policy documents (`doc_id`, text) used by retrieval/support answers.
- `golden_set.json`: 16 golden retrieval questions with `expected_doc_id`.
- `anomaly_truth.csv`: injected anomalous `order_id` values for anomaly-detection evaluation.
- `train.csv` / `test.csv`: cleaned, stratified 80/20 split outputs (seed 42).
- `train_imputed.csv` / `test_imputed.csv`: train-fence imputed datasets (train stats only).

## Environment and reproduction

Python 3.11 (CPU-compatible, Windows/Linux). Pinned dependencies: `requirements.txt`. Use a local virtual environment if desired. Generator seed is 2026; downstream ML split/randomized steps use seed 42. Run commands from repo root (`PYTHONPATH=.` where shown). Commands marked **[regenerates]** overwrite existing artifacts/data/reports?do not run unless you intend to regenerate.

```powershell
python -m pip install -r requirements.txt
python data/generate_data.py                  # [regenerates data/*.csv/json] -> prints rows/rates/counts
$env:PYTHONPATH='.'; python scripts/partA_clean_and_audit.py  # [regenerates train/test/imputed] -> "Part A VERIFIED ... train rows 9568 test rows 2392"
$env:PYTHONPATH='.'; python scripts/partB_eta_regression.py    # [regenerates/prints ETA baseline checks] -> baseline/CV RMSE table
$env:PYTHONPATH='.'; python scripts/partB_eta_regularisation.py
$env:PYTHONPATH='.'; python scripts/partB_eta_trees.py
$env:PYTHONPATH='.'; python scripts/partB_eta_xgboost.py
$env:PYTHONPATH='.'; python scripts/partB_eta_m5_lasso_grid.py
$env:PYTHONPATH='.'; python scripts/partB_eta_m5_xgboost.py
$env:PYTHONPATH='.'; python scripts/partB_eta_finalize.py      # [regenerates model] -> saves eta_pipeline.joblib, final metrics
$env:PYTHONPATH='.'; python scripts/partB_cancel.py            # [regenerates model] -> saves cancel pipeline/threshold
$env:PYTHONPATH='.'; python scripts/partB_neural.py            # [regenerates model] -> saves cancel_mlp.pt
python -m scripts.partC_c1_segmentation       # -> WCSS/Dunn table, selected K=3
python -m scripts.partC_c2_profiles           # -> segment profiles + PCA
python -m scripts.partC_c3_anomaly             # -> Z/IQR/IF metrics
python -m scripts.partC_c4_sensitivity         # -> contamination 0.005/0.01/0.02 table
python -m scripts.partC_c5_recommendations     # -> sparsity + RMSE + top-5 recs
python -m scripts.partD_d1_triage              # -> triage metrics (deterministic stub)
python -m scripts.partD_build_index            # [rebuilds chroma_store/] -> collection/count/backend sample query
python -m scripts.partD_d3_retrieval           # -> dense/BM25/hybrid/hybrid+CE metrics
python scripts/partD_d4_grounded_answers.py --report reports/d4_grounded_answers_report.md --json-out reports/d4_grounded_answers_summary.json  # [regenerates D4 report/json]
python scripts/partD_d5_guardrails.py          # [regenerates D5 report/json]
$env:PYTHONPATH='.'; python -m scripts.partD_d6_evaluation  # [regenerates D6 artifacts]
python tests/api_checks.py                     # -> ends with API_CHECKS_PASS
python mlops/pipeline_gates.py --train-csv data/train.csv --test-csv data/test.csv  # -> OVERALL: PASS
python scripts/partE_e4_monitoring_demo.py     # -> 200-request latency/log summary
python scripts/partE_e5_drift.py               # -> drift report (original vs shifted copy)
python scripts/partE_e6_fairness.py            # -> fairness/oversight JSON
python -m pytest -q                            # -> 553 passed, 1 warning (verified)
python -m compileall -q src app guardrails scripts tests mlops  # -> exit 0
```

Part D D2 builds a persistent TF-IDF Chroma retrieval index (`chroma_store/`, gitignored) over `data/help_center.json`. The exact build command is `python -m scripts.partD_build_index`.

## Implementation choices and limitations

- No paid APIs/credentials. Part D triage, grounded answer generation, and judge are deterministic local stubs (disclosed, not LLM/semantic models).
- Dense retrieval uses TF-IDF cosine vectors in a local Chroma persistent collection; BM25 and hybrid RRF (k=60) are compared; cross-encoder reranker is unavailable and falls back to hybrid (identical).
- Missing `chroma_store/` does not break the API: `/support/ask` returns the fixed refusal (`"I don't have information about that. Please contact support."`) with `refused=true`.
- Dockerfile/.dockerignore are provided; Docker build/run was **not verified** because Docker was unavailable in the development environment. Local Uvicorn `/health` was verified.

## Running the API

```powershell
python -m pip install -r requirements.txt
python -m scripts.partD_build_index   # only if chroma_store/ is missing
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Endpoints: `GET /` (service info), `GET /health` (`{"status":"ok"}`), `GET /info` (model versions/features), `POST /predict/eta` (raw order JSON -> `eta_minutes`), `POST /predict/cancel-risk` (raw order JSON -> probability/flag/threshold), `POST /support/ask` (`{"question":...}` -> answer/refusal + sources + guardrail decisions). If the Chroma index is missing, support returns the fixed refusal and no fabricated sources.

## Responsible use

This is a synthetic-data academic system, not a production Zomato deployment. Results are reproducible from saved scripts/artifacts but may vary only if regeneration commands are rerun. Model outputs can be wrong (especially rare/shifted segments) and must not trigger automatic punitive actions. Use the 3-band cancellation oversight policy, release gates, drift checks, and fairness monitoring before any real-world decision. Prediction logs are privacy-safe (no raw request bodies/IDs/questions/policy text). Human review is required for high-impact cancellation interventions.
