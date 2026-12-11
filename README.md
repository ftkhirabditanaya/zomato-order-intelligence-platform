# Zomato Order Intelligence Platform

A reproducible synthetic-data and machine-learning project for delivery-time prediction, cancellation-risk detection, customer intelligence, and retrieval-augmented customer support. The PDF brief is authoritative; this repository uses no real Zomato data, no paid APIs, no secrets, and no notebooks. Current milestone: **Part A complete**.

## Part A reproduction

Run from repository root with Windows PowerShell (Python 3.11 or 3.12):

```powershell
python -m pip install -r requirements.txt
python data/generate_data.py
```

The generator is saved **unchanged** as `data/generate_data.py`, uses NumPy seed `2026`, writes paths relative to the current directory, and produces eight files in `data/`. Actual output:

```text
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
```

Run full Part A from repository root:

```powershell
$env:PYTHONPATH='.'
python scripts/partA_clean_and_audit.py
```

Expected printed ending:

```text
cleaned row count: 11960
Part A VERIFIED
train rows 9568 test rows 2392
```

Part A outputs `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv`, and `reports/partA_data_audit.md`. `src/cleaning.py` provides `clean_orders`, `assert_clean_orders`, `flag_outliers`, and `impute_train_test`; train-only statistics; no plots. Full Part B–E reproduction will be documented in order after those milestones are implemented and verified. All project scripts will run from repository root with `PYTHONPATH=.` so `import src`, `import app`, `import guardrails`, and `import mlops` resolve. Random seeds for project scripts are `42`; only the supplied generator uses `2026`.

## Data dictionary

### `orders.csv` (raw, deliberately dirty)

| Column | Meaning |
|---|---|
| `order_id` | Order identifier; 12,000 unique real orders plus 400 exact duplicate rows in raw output |
| `customer_id` | Joins to `customers.csv` |
| `restaurant_id` | Joins to `restaurants.csv` |
| `order_ts` | Order time text in `YYYY-MM-DD HH:MM` or `DD/MM/YYYY HH:MM`; original window starts 2026-01-01 and generated timestamps fall within the stated 2026-01-01 to 2026-04-30 window |
| `city` | Customer city; inconsistent case, stray spaces, and `Bangalore` spelling variants are injected; canonical city later `Bengaluru` |
| `items` | Number of items; 25 raw rows with impossible `0` are injected |
| `order_value_inr` | Basket value in Indian rupees; object/text dirt including `INR 1,240`, commas, and unit text; extreme anomaly baskets retained |
| `distance_km` | Restaurant-to-customer distance; missing injected; 15 raw `-1.0` impossible rows injected |
| `prep_time_min` | Kitchen preparation time; missing injected |
| `rider_load` | Orders already assigned to rider; missing injected |
| `weather` | `clear`, `rain`, `heavy_rain`, or text `NA` for missing |
| `payment_mode` | `upi`, `card`, `cod`, `wallet` |
| `promo_used` | 0/1 promo indicator |
| `delivery_time_min` | Delivery-time target for Part B Stage 1 |
| `cancelled` | 0/1 cancellation target for Part B Stage 2; stratification field for Part A split |
| `refund_issued` | 0/1 recorded after outcome; **leaky, excluded from order-time features** |

### Other generated files

- **`restaurants.csv`**: `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1–3); 240 restaurants.
- **`customers.csv`**: `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; 1,800 customers with three hidden behavioral segments.
- **`anomaly_truth.csv`**: `order_id`; 120 IDs of injected abnormal baskets; used only to score Part C anomaly detection.
- **`interactions.csv`**: `user_id`, `restaurant_id`, `rating` (1–5); separate 3,000-user × 80-restaurant rating panel, ~92% sparse; `user_id` is not `customers.csv.customer_id`.
- **`tickets.csv`**: `ticket_id`, `text`, `category`; 600 tickets; categories `delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`.
- **`help_center.json`**: list of 18 `{"doc_id", "text"}` synthetic policy documents.
- **`golden_set.json`**: list of 16 `{"question", "expected_doc_id"}` retrieval evaluation items.

Part A generated outputs are `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv`; train/test retain missing values, imputed files do not. `data/oos_questions.json` is Part D out-of-scope evaluation data written by the project, not by the supplied generator.

## Repository layout

`src/` importable modules; `scripts/` ordered runnable entry points; `data/` source+generated data; `models/` saved artifacts; `reports/` seven Markdown reports; `experiments/` experiment log; `prompts/`; `app/` FastAPI; `guardrails/`; `mlops/`; `tests/`; `docs/` checklists/model cards/decisions/verification; `logs/` runtime logs; `chroma_store/` rebuilt retrieval index.

See `docs/requirements_checklist.md` for every PDF requirement and `docs/progress_checklist.md` for actual status. No plots, screenshots, PDFs, notebooks, audio, video, or other prohibited artifacts are required or committed. No external repository, hosted app, dashboard, or shared-drive link is used.

## Model safety

Saved scikit-learn/XGBoost artifacts must be loaded only from a trusted local repository. **Never load `.joblib`, `.pkl`, or `.pt` from an untrusted source.** Runtime prediction logs never contain raw request bodies, personal data, secrets, or keys.

## Part D D1 prompt-engineered ticket triage

D1 implements `app.triage.classify_ticket(text, prompt)` with **a deterministic keyword-rule stub, not LLM inference**. No suitable cached local instruction model was available; no model downloads, paid APIs, credentials, or account-gated services are used; less than 4 GiB physical memory was free. The original brief permits this stub. Output must be JSON with exactly one key `category`, whose value is one of `account`, `delivery_delay`, `food_quality`, `payment_failure`, `refund`, `wrong_item`; malformed, missing-key, extra-key, invalid-label, and invalid outputs are rejected/counted, never silently mapped to a valid label.

Two templates are checked in: `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`. The few-shot prompt has six real `tickets.csv` worked examples, one per category, exact-text-disjoint from evaluation. Evaluation uses `tickets.sample(100, random_state=42)`, no stratification, identical tickets for both prompts, accuracy, invalid-output rate, per-class precision/recall, fixed-order complete 6x6 confusion matrices, and reproducible actual metrics. The disclosed stub produces identical zero-shot/few-shot outputs + metrics; it does not claim LLM or few-shot performance.

Reproduce from repository root:

```powershell
$env:PYTHONPATH='.'
python -m scripts.partD_d1_triage
```

Results + limitations: `reports/partD_support_assistant.md`, D1 only; no retrieval, RAG, guardrails, or later Part D tasks. Actual D1 results in this checkout: zero-shot accuracy `1.000000`, invalid-output rate `0.000000`, per-class precision/recall `1.000000`, diagonal 6x6 confusion matrix; few-shot metrics are identical. These are deterministic-stub results on synthetic data, not model-based production performance.
