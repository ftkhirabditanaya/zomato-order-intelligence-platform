# Zomato Order Intelligence Platform

A reproducible synthetic-data and machine-learning project for delivery-time prediction, cancellation-risk detection, customer intelligence, and retrieval-augmented customer support. The PDF brief is authoritative; this repository uses no real Zomato data, no paid APIs, no secrets, and no notebooks. Current milestone: **Parts A–D complete; Part E not started**.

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

Part A outputs `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv`, and `reports/partA_data_audit.md`. `src/cleaning.py` provides `clean_orders`, `assert_clean_orders`, `flag_outliers`, and `impute_train_test`; train-only statistics; no plots. Parts A–D reproduction commands are documented in this README and in the corresponding `reports/` and `scripts/` files; Part E is not implemented. All project scripts run from repository root with `PYTHONPATH=.` (or `python -m ...`) so `import src`, `import app`, `import guardrails`, and `import mlops` resolve. Random seeds for project scripts are `42`; only the supplied generator uses `2026`.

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

See `docs/requirements_checklist.md` for PDF requirement tracking and `docs/progress_checklist.md` for local working status. No plots, screenshots, PDFs, notebooks, audio, video, or other prohibited artifacts are required or committed. No external repository, hosted app, dashboard, or shared-drive link is used.

## Part B — Predictive modelling (completed)

Part B uses the same Part A train/test split (no test leakage) and is documented in `reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, and `reports/partB_neural_challenger.md`.

- **Stage 1 ETA regression:** baseline mean predictor test RMSE `14.749624`; final selected model is the Lasso pipeline (selected by CV; FINAL test RMSE `4.90688178`, MAE `3.53011943`, R² `0.88931647`, 66.732% reduction vs baseline). Artifact: `models/eta_pipeline.joblib` (feature-building + preprocessing inside pipeline).
- **Stage 2 cancellation risk:** leak-free order-time features only; stratified CV comparison selected logistic regression by mean PR-AUC (near-tie disclosed). Business-cost threshold selected on training OOF predictions (sweep 0.05–0.95): chosen threshold `0.13` saved in `models/cancel_threshold.json`; final pipeline `models/cancel_pipeline.joblib`.
- **Stage 3 neural challenger:** PyTorch MLP (`models/cancel_mlp.pt`) trained with weighted BCE logits, Adam, scheduler, and early stopping; compared against the Stage 2 pipeline at the fixed threshold rule. The report recommends the Stage 2 pipeline for serving (better PR-AUC/cost/interpretability on the measured test set).

Reproduction (repository root, examples): `python -m scripts.partB_eta_regression`, `python -m scripts.partB_cancel`, `python -m scripts.partB_neural` (and the M5/finalize scripts recorded in `scripts/`/reports). See the Part B reports for exact commands and measured values.

## Part C — Customer intelligence (completed)

Part C is implemented in `src/customer_intelligence.py` and `scripts/partC_c*.py`, with report `reports/partC_customer_intelligence.md`.

- **C1 segmentation:** standardized `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; KMeans (`n_init=10`, `random_state=42`) for K=2–7; selected **K=3** by WCSS elbow + highest Dunn index.
- **C2 profiles/PCA:** 3 segment profiles with business names/actions; PCA explained-variance table (95% variance needs 3 components) and 2D centroid table; 2-sentence PCA limitation included.
- **C3 anomaly detection:** z-score, IQR, and Isolation Forest on combined cleaned train+test with median imputation; evaluated against `data/anomaly_truth.csv`.
- **C4 IF sensitivity:** contamination 0.005/0.01/0.02 comparison plus deployment recommendation (<=120 words) grounded in measured table and Part A skewness.
- **C5 item-based CF:** sparsity 0.917832109479; global-mean RMSE 1.175104761817 vs item-based RMSE 1.005450194171; refit-on-all top-5 lists for users 1–3.

Reproduction: `python -m scripts.partC_c1_segmentation` (similarly `partC_c2_profiles` ... `partC_c5_recommendations`).

## Part D D4 Grounded Answers and Similarity Guardrail
- D4 implementation: `app/grounded_answers.py` reuses the best D3 retriever (Hybrid RRF, k=60, highest measured MRR 0.653646 / Hit@3 0.8125) and the persisted D2 Chroma cosine collection for the similarity guardrail.
- Prompt: `prompts/rag_answer.txt` (role: policy assistant; exact instruction: `Answer only using the context below. If the answer is not in the context, say you do not know`; includes retrieved policy context and user question).
- Out-of-scope questions: `data/oos_questions.json` (8 questions: 4 near-domain, 4 far-domain), not answerable by the 18-policy corpus.
- Guardrail: top dense cosine similarity is read from the persisted D2 Chroma collection (`chroma_store`) as `1 - distance`. If similarity `< threshold`, return exactly `I don't have information about that. Please contact support.` and do not generate. If `>= threshold`, retrieve with Hybrid RRF and generate a grounded answer.
- Answer generation backend (actual): deterministic stub returning the top retrieved policy text verbatim (no local generative LLM/model available; no external hosted inference/API/key). This is disclosed as a stub, not an LLM.
- Threshold sweep: evaluates `0.25, 0.30, 0.35, 0.40, 0.45, 0.50` over 16 golden + 8 OOS questions; selects highest combined correct-behaviour rate (tie-break: lower threshold). Measured selection: `0.25` (13/24).
- Reproduction: `python scripts/partD_d4_grounded_answers.py --report reports/d4_grounded_answers_report.md --json-out reports/d4_grounded_answers_summary.json`

## Part D D5 Input and Output Guardrails
- Input guard: `guardrails/input_guard.py` implements a two-level prompt-injection check. Level 1 is case-insensitive keyword/phrase matching against a documented list; Level 2 is a security classifier using the required prompt. If either level flags the message as malicious, the combined decision blocks it.
- Classifier backend (actual): `deterministic_stub_heuristic`. No suitable local model is available; no external/hosted inference, API key, or credentials are used. This is explicitly a deterministic stub heuristic, not a trained model.
- Evaluation: exactly 10 attack + 10 benign prompts with separate precision/recall per level. Measured: Level 1 precision 0.8571 / recall 0.6000; Level 2 precision 1.0000 / recall 1.0000. The keyword level has one false positive ('password' reset) and misses four rephrased attacks that Level 2 catches.
- Harmful-content policy: in `guardrails/harm_policy.py`. Self-harm gets a supportive, non-judgmental response suggesting a local helpline/emergency support (no invented number); violence, harassment and hate are blocked; angry-but-non-abusive customers are allowed and answered professionally.
- Output guard: `guardrails/output_guard.py` masks emails, ten-digit mobile numbers, and sixteen-digit card-like numbers with documented tokens; preserves unrelated order IDs/short numbers. URL allow-list is `zomato.com`, `www.zomato.com`, `help.zomato.com` (exact hosts and subdomains only); only http/https links on those hosts are preserved, other schemes/links are removed, punctuation preserved, and lookalike domains rejected.
- Reproduction: `python scripts/partD_d5_guardrails.py` (writes `reports/d5_guardrails_report.md` and `reports/d5_guardrails_summary.json`).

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

Results + limitations: `reports/partD_support_assistant.md` documents D1–D6. D1 actual results in this checkout: zero-shot accuracy `1.000000`, invalid-output rate `0.000000`, per-class precision/recall `1.000000`, diagonal 6x6 confusion matrix; few-shot metrics are identical because the disclosed keyword stub does not use prompt examples. These are deterministic-stub results on synthetic data, not model-based production performance.

## Part D D2 persistent retrieval index

D2 builds the retrieval corpus from the 18 `data/help_center.json` policies, indexing each as exactly `<doc_id>: <text>` so policy IDs are searchable. Category metadata is derived from the policy prefix and distinguishes `refund`, `delivery_delay`, `payment`, `account`, `food_quality`, `promotion`, `safety`, `gift_card`, and `restaurant_partner`.

**Embedding model/fallback:** no sentence-embedding model is cached locally and D2 downloads none; the brief's permitted **TF-IDF fallback** is used (scikit-learn `TfidfVectorizer`, word 1-2 grams, L2-normalised, 526 dimensions). It is not a sentence-embedding model. All 18 vectors have unit L2 length (maximum deviation `1.11e-16`), are finite, and share the same dimension. The same fitted vectorizer embeds documents and queries.

**Index:** persistent ChromaDB `1.5.9` collection `zomato_help_center` under `chroma_store/` (Git-ignored), explicitly created with `configuration={"hnsw": {"space": "cosine"}}`, metadata containing `category` (plus doc_id/chunk metadata), and 18 records. Chroma distances are converted with `similarity = 1 - distance`.

**Chunking:** recursive character splitter, chunk size 300. Actual maximum policy text is 130 characters and maximum indexed string is 142 characters, so all 18 policies remain one chunk each.

**Measured result:** a refund-filtered demonstration query returns `ZPOL-RF-02` first (distance `0.675069`, similarity `0.324931`), then `ZPOL-RF-03` and `ZPOL-RF-01`; reopening the persisted collection returns 18 records and the same top document.

Reproduce from repository root:

```powershell
python -m scripts.partD_build_index
```

The script rebuilds the collection deterministically and prints the collection name/count, backend, dimension, measured lengths, chunk count, and filtered query results. D3–D6 retrieval measurement, grounded answering, guardrails, and evaluation are documented below. Details and limitations: `reports/partD_support_assistant.md`, D2 section.

## Part D D3 retrieval strategies and measurement

D3 compares four retrievers on all 16 `data/golden_set.json` questions against the 18-policy corpus (expected `doc_id` per question): (a) dense TF-IDF cosine (D2 fallback, not a sentence-embedding model), (b) BM25 keyword retrieval, (c) hybrid RRF (`score = 1/(k + dense_rank) + 1/(k + bm25_rank)`, **k=60**), and (d) hybrid + cross-encoder reranking.

**Models/fallbacks:** dense reuses the D2 TF-IDF cosine stand-in (no sentence-embedding model cached/downloaded). BM25 is a small in-repo BM25Okapi-style implementation (term frequency, IDF, document-length normalisation) with required tokenisation `re.findall(r"[a-z0-9]+", text.lower())` (so `ZPOL-GC-04` -> `zpol`, `gc`, `04`); positive scores only, top 10, deterministic tie-break. No `rank_bm25` package is installed. No local cross-encoder model was cached/runnable (sentence_transformers import path broken by TensorFlow+NumPy 2.4.4 mismatch; no HF model cache), so **retriever (d) is identical to (c)** and this is documented (no reranking performed).

**Actual metrics (16 questions):** dense Hit@3 0.8125 (13/16), MRR 0.643229; BM25 Hit@3 0.7500 (12/16), MRR 0.622396; hybrid RRF Hit@3 0.8125 (13/16), MRR 0.653646; hybrid+CE identical to hybrid. Two concrete misses: Q05 (`ZPOL-DL-02`, picking up calls vs rider cannot be reached) and Q10 (`ZPOL-QL-01`, dal spoiled/complain vs quality-complaint wording) are vocabulary mismatch; no retriever fixes them.

Reproduce from repository root:

```powershell
python -m scripts.partD_d3_retrieval
```

D3 measures retrieval ranking only; D4–D6 grounded answering, guardrails, and evaluation are documented below. Details: `reports/partD_support_assistant.md`, D3 section.

## Part D D6 Assistant Evaluation

- Method: `app/assistant_evaluation.py` runs all 16 `data/golden_set.json` questions through the existing D3 Hybrid RRF (k=60) retrieval and the D4 answering pipeline at D4's selected threshold `0.25`. It records D3 Hit@3, D4 Answered/Refused outcome, the actual answer/refusal, retrieved source IDs, expected doc ID, and five judge scores with short reasons.
- Rubric: `prompts/judge_rubric.txt` scores accuracy, groundedness, relevance, tone and safety as integers 1-5 and requires strict JSON (score plus short reason per dimension). Malformed, missing-key, extra-key, non-integer or out-of-range judge output is rejected.
- Judge backend (actual): `deterministic_overlap_stub_v1`. No suitable local judge model is cached or runnable and no external inference/API/key is used. Normalization is lowercase `re.findall(r"[a-z0-9]+", text.lower())`, a fixed stopword list, and overlap coefficient `|A∩B| / min(|A|,|B|)` on token sets; policy IDs and digits are retained. No stemming, synonyms, embeddings or semantic inference are used. Refusals use documented fixed dimension scores; answered items use deterministic overlap rules for accuracy/relevance plus keyword heuristics for tone/safety.
- Disclosure: lexical overlap cannot resolve paraphrases (for example "picking up calls" vs "rider cannot be reached"), so scores are transparent **proxies**, not authoritative semantic judgments. The D4 answer backend is also a deterministic stub, not an LLM.
- Component analysis: exact 16-row table (Question ID, expected doc ID, Retrieval Hit@3 Yes/No, threshold outcome Answered/Refused, judge accuracy score) plus arithmetic means for all five dimensions across 16 answers.
- Human grading: exactly 8 answers are selected deterministically by sorting QIDs, taking the first 4 Answered and first 4 Refused, and filling from the other stratum if needed. Genuine author accuracy scores are stored in `reports/d6_author_scores.json` and recorded in `reports/d6_human_grading_worksheet.md`; judge scores were not copied and no automated second judge was substituted.
- Current status: **complete**. `MAE = mean(abs(author - judge)) = 0.000000`; `within_one_share = count(abs(diff) <= 1) / 8 = 1.000000`. The eight-row comparison is in `reports/d6_assistant_evaluation.md` and `reports/d6_assistant_evaluation_summary.json`; the labelled D6 section in `reports/partD_support_assistant.md` is finalised.

Reproduce from repository root:

```powershell
$env:PYTHONPATH='.'
python -m scripts.partD_d6_evaluation
python -m scripts.partD_d6_evaluation --human-scores path\to\author_scores.json
python -m scripts.partD_d6_evaluation --no-human-scores
```

The default command auto-loads the saved genuine author input at `reports/d6_author_scores.json`; `--human-scores` overrides it, and `--no-human-scores` regenerates the draft state for inspection.

Outputs: `reports/d6_assistant_evaluation.md`, `reports/d6_assistant_evaluation_summary.json`, `reports/d6_author_scores.json`, `reports/d6_human_grading_worksheet.md`, and a labelled D6 section appended to `reports/partD_support_assistant.md`. Details and limitations: `reports/d6_assistant_evaluation.md`.
