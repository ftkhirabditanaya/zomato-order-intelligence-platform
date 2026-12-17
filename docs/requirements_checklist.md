# Zomato Order Intelligence Platform — Complete Requirements Checklist

Source of truth: `Capstone_Project___Zomato_Order_Intelligence_Platform.pdf` (35 pages). The PDF is authoritative. This checklist does not simplify requirements; if a requirement is unclear or conflicts, stop and ask before a consequential assumption.

Statuses: `NOT STARTED`, `IN PROGRESS`, `IMPLEMENTED`, `TESTED`, `VERIFIED`.

## Global / Submission

| Requirement | Status | Evidence / output |
|---|---|---|
| 20-day sprint 2026-12-01 to 2026-12-20; Parts A→E ordered; later Parts consume earlier outputs | NOT STARTED | Roadmap; milestone order |
| Total 100 marks: A10 B42 C12 D20 E16; B split Stage1=18 Stage2=16 Stage3=8; D split triage4 retrieval3 + retrieval5 + grounded2.5 + guardrails3 + evaluation2.5 =20; E split API3.5 packaging1.5 gates2.5 logging2 drift2 RAI3 versioning1.5 =16 | NOT STARTED | Reports/logs |
| Synthetic fictional data only; no real Zomato data/policy/system; no paid APIs/subscriptions/account-gated models; no secrets | VERIFIED for Part A | generator; no keys |
| Free CPU-compatible resources; Python 3.11 or 3.12; exact pinned requirements; state stack used | IN PROGRESS | Python 3.11.0; requirements.txt |
| Required dependencies checked separately; fallbacks only as PDF permits | IN PROGRESS | environment audit; no silent substitutions |
| One submission; exactly one public GitHub repository; one `main` branch; no per-Part submissions; link `https://github.com/<username>/<repository>/tree/main`; no second repo; no hosted app/dashboard/shared docs/video; no other graded links | Part A verified; final submission pending Parts B–E | public repo `ftkhirabditanaya/zomato-order-intelligence-platform`; `main` pushed |
| Everything needed inside repo: code, generated data, Markdown reports, saved models, verification logs, README; no external link substitute; external tool output pasted as text/tables/commands | NOT STARTED | repository audit day 20 |
| Text only; plain `.py`; Markdown tables/prose; no images/screenshots/PDFs/slides/presentations/video/audio; no `.ipynb`; no committed plots; no prohibited binary deliverables | VERIFIED for current files | `.gitignore`; current tree |
| No committed API keys/tokens/passwords; nothing in project requires one | VERIFIED | secret scan day 20 |
| Deadline repo state on main 2026-12-20 23:59 IST; commits after ignored | NOT STARTED | git history audit |
| Git: ≥12 commits; ≥8 calendar days; Dec 1–20 2026; each message ≥5 meaningful words; accurate messages; no entire-project single commit; no artificial commits; no falsified/backdated dates; no claims without real commits | NOT STARTED | actual `git log`; single-session limitation noted |
| experiments on main only merged; code in modules `src/`, not one long script | IN PROGRESS | modular design |
| Fresh-clone reproduction day 20; exact ordered commands from root with `PYTHONPATH=.`; one-line result each prints; run `python -m` equivalent accepted | NOT STARTED | README + verification log |

## Required Repository Layout / Filenames

Required root files: `README.md`, `requirements.txt`, `Dockerfile`, `.dockerignore`, `.gitignore`.

| Path | Status |
|---|---|
| `data/generate_data.py` unchanged | TESTED |
| `data/` all generated outputs + Part A train/test + Part D OOS | IMPLEMENTED | Generated data, Part A split/imputed files, and `data/oos_questions.json` present |
| `data/orders.csv`, `restaurants.csv`, `customers.csv`, `anomaly_truth.csv`, `interactions.csv`, `tickets.csv`, `help_center.json`, `golden_set.json` | TESTED for generated 8 |
| `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, `data/test_imputed.csv` | VERIFIED | Present; used by Parts A/B/C pipelines/reports |
| `data/oos_questions.json` 8 questions; ≥3 near-domain + ≥3 far-domain | VERIFIED | 8 questions present (4 near_domain, 4 far_domain) |
| `src/cleaning.py`, `src/features.py`, other importable modules; all scripts read/write repo-relative paths; seeds 42 (generator 2026) | `src/features.py` Milestone1 VERIFIED; Stage1 rest NOT STARTED |
| `scripts/` ≥1 runnable per Part; `partA_*.py`, `partB_eta*`, `partB_cancel*`, `partB_neural*`, `partC_*`, `partD_*`, `partD_build_index.py`, `partE_*`; reference `scripts/partA_clean_and_audit.py` accepted any `partA_*.py` | IN PROGRESS | A–D scripts present (including `partD_build_index.py` and all C1–C5/D1–D6 scripts); no Part E scripts yet |
| `reports/partA_data_audit.md` | VERIFIED | Present with cleaning/EDA/hypothesis evidence |
| `reports/partB_eta_model.md` | Part B Stage1 M1–M8 VERIFIED |
| `reports/partB_cancel_risk.md` | Stage2 tasks9–16 VERIFIED |
| `reports/partB_neural_challenger.md` | Stage3 tasks17–21 VERIFIED |
| `reports/partC_customer_intelligence.md` | VERIFIED | Created/committed; C1–C5 sections and measured values documented |
| `reports/partD_support_assistant.md` | VERIFIED | D1–D6 sections present with measured metrics, fallbacks, and limitations |
| `reports/partE_serving_and_responsible_ai.md` | NOT STARTED | Part E not started |
| `experiments/experiment_log.csv` | 37 rows;12 Lasso +24 XGBoost +1 FINAL; schema+hash+empty test rules verified |
| `models/eta_pipeline.joblib` <25MB | VERIFIED size3445 SHA2032e693... reload |
| `models/cancel_pipeline.joblib` <25MB | VERIFIED size3569 SHA3537650... reload |
| `models/cancel_threshold.json` | VERIFIED threshold.13 cost120 FN15FP trainOOF sweep; no test selection |
| `models/cancel_mlp.pt` <25MB | VERIFIED size24117 reload logits1e-6 |
| `prompts/triage_zero_shot.txt`, `triage_few_shot.txt`, `rag_answer.txt`, `judge_rubric.txt` | VERIFIED | All four prompt/rubric files present and used by D1/D4/D6 |
| `app/main.py` FastAPI | NOT STARTED | Part E not started |
| `guardrails/input_guard.py`, `guardrails/output_guard.py` top-level package not inside app | VERIFIED | Top-level `guardrails/` package present; input/output guards implemented and tested |
| `mlops/pipeline_gates.py`, `monitoring.py`, `drift.py` | NOT STARTED | Part E not started |
| `tests/api_checks.py` plain Python asserts; `TestClient(app)` context manager; startup runs | NOT STARTED |
| `docs/verification_log.md`, `model_card_eta.md`, `model_card_cancel_risk.md`, `decisions.md` | NOT STARTED |
| `logs/predictions.jsonl` runtime only; `.gitignore`; sample lines in verification log; no personal data/request bodies/keys | NOT STARTED |
| `chroma_store/` persisted collection; `.gitignore`; rebuilt by `scripts/partD_build_index.py` | NOT STARTED |
| `.gitignore` at least `__pycache__`, virtualenv, Chroma store, prediction logs | VERIFIED |
| `.dockerignore`, slim Docker, cached requirements before code, port8000 host0.0.0.0 Uvicorn | NOT STARTED |
| model versions; saved models independently loadable; no untrusted joblib loading; model files <25MB | NOT STARTED |

## Part A — Data Foundation and Statistical Audit (10 marks)

### A1 Repository + unchanged generator
| Requirement | Status |
|---|---|
| create repo required layout | TESTED |
| `data/generate_data.py` unchanged; run from root `python data/generate_data.py`; writes `data/`; seed2026; only NumPy/pandas; commit script+outputs | TESTED |
| README data dictionary table `orders.csv` + one line per other file | VERIFIED | README includes orders dictionary table and one-line descriptions for other generated files |
| eight files; six CSV + two JSON; exact outputs | TESTED |
| restaurants240 exact columns/formulas | TESTED |
| customers1800 three latent segments exact mu seed2026 exact columns | TESTED |
| orders12000 clean +400 exact duplicates =12400 raw; exact formulas; IDs100001+; Jan1–Apr30 2026 window | TESTED |
| `refund_issued` leaky on purpose; `cancelled` target; `delivery_time_min` target | TESTED |
| 120 anomalies items25–39 value14000–40000; `anomaly_truth.csv` order_id only; use truth only scoring Part C | TESTED |
| deliberate dirt order table only; order_value object;20% two date formats;18% city case/spaces/Bangalore;12% text INR commas;4% distance missing;3% rider_load missing;3% prep missing;240 `NA`;25 items0;15 distance-1;400 exact duplicates; shuffle seed3 | TESTED |
| interactions3000×80 separate panel; ~92% sparse; ratings1–5; hidden taste groups; user_id not customers.csv;19694 rows;2996 users; sparsity0.9179 | TESTED |
| tickets600 six categories; exact texts/tails;94–109 each | TESTED |
| 18 help docs exact doc_ids/text;16 golden questions exact; longest130/142; no invented policy | TESTED |
| actual outputs printed; if library-version slight differences use printed own figures + state; fixed facts noted | TESTED |

### A2 `src/cleaning.py clean_orders(df)` exact order
Load raw `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])`. Log row count + total missing cells across `distance_km`, `prep_time_min`, `rider_load`, `weather` after every step to `reports/partA_data_audit.md` Markdown table; append outlier+imputation rows same table.

| Step | Requirement | Status |
|---|---|---|
| cleaning1 | remove exact duplicate rows keeping first; reference raw12400→12000; missing raw1245→1200 | VERIFIED |
| cleaning2 | standardise strings strip whitespace; city title; Bangalore→Bengaluru; weather text `NA`→true missing; missing rises +240;12000→12000; missing1440 | VERIFIED |
| cleaning3 | `order_value_inr` text incl `INR 1,240`→float; parse each order_ts explicit `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M` separately, no `format=mixed`, no dayfirst whole-column; order_value/items not altered; missing1440;12000→12000 | VERIFIED |
| cleaning4 | remove `items==0`; remove negative `distance_km`; missing numeric not removed; extreme baskets intact; reference11960; missing1437; exactly40 removed | VERIFIED |

### A3 assertions plain assert fail loudly
No duplicate rows; exactly 5 cities Bengaluru/Mumbai/Delhi/Hyderabad/Pune; items≥1; distance positive wherever present; every order_ts parsed + 2026-01-01 00:00≤ts≤2026-04-30 23:59 inclusive; order_value numeric; cleaned row count11960 reference; run clean checkout; print cleaned count.

### A4 split + train-only statistics
| Requirement | Status |
|---|---|
| split cleaned 80/20 seed42 stratified `cancelled`; no test leakage | VERIFIED | `scripts/partA_clean_and_audit.py` / `reports/partA_data_audit.md` (9568/2392) |
| split before EDA/fences/imputation/feature engineering; all later stats training only; explicit | VERIFIED | Script/report state and implement training-only statistics |
| `train.csv`,`test.csv` saved after `is_value_outlier` added; missing retained; Part B imputes inside CV | VERIFIED | Train/test saved with outlier flag; missing values retained |
| `flag_outliers(train,test)`: `is_value_outlier`=1 order_value outside Q1-1.5IQR/Q3+1.5IQR; fences train only; both; counts; keep rows no cap/remove | VERIFIED | 124 train / 30 test flagged; rows retained |
| `impute_train_test(train,test)`: numeric medians + weather mode train only; both; assert zero missing; `train_imputed.csv`,`test_imputed.csv`; unimputed files keep missing | VERIFIED | Train-only medians/mode; imputed files have zero missing |
| reference Part E counts train9568 test2392; weather missing train193 test46; test never computes median/mode/fence/skew/test statistic | VERIFIED | Counts match actual artifacts/report |

### A5 merge + pandas analysis + NumPy check
Merge imputed training + restaurants + customers left on IDs; restaurant indicator `_merge_restaurant`, customer `_merge_customer`; avoid duplicate city renamed; drop `customers.city` or suffixes `("", "_cust")`; assert no left_only. On merged table:
1. mean `delivery_time_min`, order count, cancellation rate by city+weather `groupby.agg`
2. per-city % orders delivery_time_min>60
These two tables recomputed NumPy. Convert `delivery_time_min`, `city`, `weather` to NumPy arrays; no Python row loops; boolean masks+axis ops; % per city; 5×3 mean delivery by city×weather; assert pandas/NumPy within1e-6; print maximum absolute difference.

### A6 EDA training set Markdown
Skewness `delivery_time_min`,`order_value_inr` before/after log transform; top3 features correlated with `delivery_time_min` + coefficients; data-quality table four dimensions exactly:
- accuracy concrete defect + affected count + cleaning step fixed
- completeness missing values + text NA + affected + step
- consistency two date formats/city spelling/case/order values text + affected + step
- timeliness outside stated window/future + count or none found0 + step
Training-only explicit.

### A7 hypothesis tests imputed training set; alpha0.05; H0 H1 statistic p-value decision business sentence
| Test | Requirement | Status |
|---|---|---|
|1a|Shapiro-Wilk normality random500 each `clear`,`rain` `delivery_time_min`; independent two-sample t-test if both normal else Mann-Whitney U; justify from normality; define TypeI/TypeII for test1; random seed42|NOT STARTED|
|1b|mean delivery across5 cities one-way ANOVA or Kruskal-Wallis if normality check against ANOVA; interpret significance business|NOT STARTED|
|1c|chi-square independence `payment_mode` vs `cancelled`; observed+expected tables; significance does not prove causation|NOT STARTED|
|1d|95% CI mean `delivery_time_min`: xbar ±1.96*s/sqrt(n); correct interpretation; 1 sentence TypeI + TypeII meaning test1|NOT STARTED|

### A acceptance
Cleaning table exact counts; flags; zero missing; assertions; files; train-only; named indicators; no unmatched; NumPy/pandas1e-6; all hypothesis fields actual. `scripts/partA_*.py` clean checkout prints count. Standard report objective/method/implementation/metrics/tables/interpretation/business/limitations/conclusion.

## Part B — Predictive Modelling (42 marks)

### B global
No test set use for model selection, tuning, early stopping, feature selection, threshold choice; test only final figures once chosen; same Part A train/test + same test orders all3; Stage1 preprocessing design Stage2; leak-free feature set; drop first linear/full tree; `build_features` first pipeline exactly; every random seed42; no test leakage. Saved pipeline single code path; preprocessing fitted train only. All model files <25MB; untrusted joblib warning. Reports standard sections+numbers re-runnable.

### B Stage1 ETA tasks1–8 (18)
1 **framing**: target `delivery_time_min`; regression; RMSE minutes; baseline train-mean every order; baseline test RMSE reporting not choice; final reduce test RMSE≥30% vs baseline; success from FINAL experiment row; baseline+RF test reporting not log.
2 **`src/features.py build_features(df,freq_counts)` Milestone1 + full pipeline VERIFIED**:
   a join `restaurants.csv`
   b `order_ts` hour + `hour`, `is_peak_hour` peak19–21 inclusive
   c cyclical `hour_sin`,`hour_cos` sin/cos `2π hour/24`
   d restaurant frequency `restaurant_frequency` via `freq_counts` `{restaurant_id:training count}` computed once full train no target; absent0; external supplied; no recompute
   e `distance_rain_interaction=distance_km*1[weather=="rain"]` + `distance_bin` short≤3/medium3–7/long>7/missing; explicit `distance_missing` output; model excludes `distance_missing` because `distance_bin_missing` avoids exact dependence; no silent missing
   **Milestone1 output preserves rows/index; no mutation; unknown restaurant safe; `order_value_inr` numeric; no target; no leakage.**
   **Milestone2 `split_xy` + `build_preprocessor` + `make_eta_pipeline` verified; numeric median+scale; categorical missing+OHE; handle_unknown; no test stats; raw order_ts input; no `train_imputed`.**
   first step every saved pipeline `FunctionTransformer(build_features,kw_args={"freq_counts":freq_counts})`; no recompute new data; ColumnTransformer after; imputation; numeric scaling; onehot unknown ignore; fitted train; linear OneHotEncoder(drop="first",handle_unknown="ignore") to avoid rank deficiency; tree may full; linear dense X + intercept `np.linalg.matrix_rank(np.column_stack([np.ones(len(X)),X]))`, print rank+`X.shape[1]+1`, full rank; X`.toarray()`.
   leakage register every `orders.csv` column excluded reason incl order_id,cancelled,refund_issued,target; raw order_ts replaced; customer_id excluded identifier; is_value_outlier excluded; `prep_time_min`,`rider_load` **KEEP available order-time** with missing inside pipeline; serving PartE follows. `tests/test_features.py` 14 passed; `reports/partB_eta_model.md`.
3 **linear + KNN Milestone2 VERIFIED**: reusable ColumnTransformer + LinearRegression + KNeighborsRegressor scaled; train-mean baseline; train/val/CV RMSE; baseline test reporting-only not selection; k odd3..31;5fold shuffle seed42 training; table meanCV RMSE per k; best k=15 actual; linear top3 abs coefficients + minutes meaning; numeric standardized unit; onehot difference from named baseline `clear`.
4 **regularization Milestone3 VERIFIED**: Ridge/Lasso/ElasticNet shared pipeline; log alpha grid≥8 + ElasticNet l1_ratio [.1,.25,.5,.75,.9]; 5fold seed42 negRMSE; chosen `alpha` + `l1_ratio`; actual comparison + selected Lasso alpha0.013894954943731374; **10 exactly-zero +22 nonzero** + feature names; no rounding; Lasso L1 sparsity + correlated tradeoff; Ridge L2 shrink; ElasticNet mixed; convergence investigated0. **Full rank** actual full original train X32 +intercept33 rank33 full; corrected raw restaurant_id + distance_missing/distance_bin missing redundancy; preserve restaurant_frequency + distance_bin + joined restaurant + restaurant_id output; tests + docs.
5 **trees**: one ETA validation split once `train_test_split(train,test_size=.2,random_state=42)` no stratification; reused all; **RandomForest M4 Phase1 VERIFIED**: `RandomForestRegressor n_estimators=100 max_features=sqrt max_depth=None min_samples_leaf=1 bootstrap oob_score random_state42`, full OHE, val RMSE5.471917873404374 val MAE4.094243469174503 val R².8537405497199954 trainRMSE2.1016873738035446 trainR².9793290484221278 OOB.8497869389538879; val≠OOB explained; top5 impurity + permutation actual + why disagree. RF on80 val20 no test no tuning. **XGBoost M4 Phase2 VERIFIED**: pinned3.0.5; val RMSE4.900107646785329 val MAE3.578962111597649 val R².8827113365565766 trainRMSE4.400075518760731 trainR².9093965990232916 best_iteration184 best_score4.900107645530388 rounds_run210 stopped_early; correctly transformed eval_set; same val; no test. no early_stopping_rounds inside cross_validate/GridSearch/RandomizedSearch. **M4 Phase3 VERIFIED; M4 complete**: canonical seven-model val comparison; discrepancy original M2 `4.7661487556546875/4.777056282849978` vs corrected post-M3 `4.766785972723234/4.776297241510386`, cause raw restaurant_id + distance_missing removed + full-rank corrected shared features, original committed history preserved; val/CV/OOB/early distinctions; lowest valRMSE Lasso; lowest valMAE XGBoost; largest train-val gap RF; honest overfit/underfit + ensemble + operational + limitations. **M5 Lasso + XGBoost VERIFIED; M5 complete; M6 FINAL + test verified; M7 residual verified; M8 artifact verified.**
6 **protocol/tuning/tracking**: train+validation+CV test never chosen; test once final chosen; exhaustive GridSearchCV one family + RandomizedSearchCV≥20 another; `experiments/experiment_log.csv`; columns exact `run_id,model,data_version,params_json,cv_rmse_mean,cv_rmse_std,val_rmse,test_rmse,test_mae,test_r2,notes`;≥12 runs; `data_version` SHA256 `data/train.csv`64 same every row hashlib; `val_rmse` same split other80 before refit; FINAL chosen config same fit before whole-train refit; test_* empty every row except exactly one FINAL with test RMSE/MAE/R²; baseline/RF test not log. **M5 Phase1 exhaustive Lasso12 + Phase2 XGBoost24 VERIFIED.** Lasso `model__alpha=np.logspace(-4,1,12)`; shared KFold5 seed42 negRMSE; per-candidate val; `alpha=.01873817422860383`,CV4.802005663795324,val4.767394160403315. XGBoost `n_iter=24`, safe no early/CV eval. **M6 FINAL `Lasso`,testRMSE4.90688178,testMAE3.53011943,testR2.88931647**; val4.76739; test fields only FINAL; baseline test14.7496 improvement66.732%.
7 **residual/segments**: test residual actual-pred mean/std; RMSE by city;3 distance bands short/medium/long cut points stated; missing distance no band separate row RMSE+resid std; reference~90/91; state widening or not; presentation; business typical off X min;2 limitations incl least reliable.
8 **artifact**: joblib `models/eta_pipeline.joblib`; SHA256 report; <25MB; constrained RF + compress3 if needed; print size; loaded predict5 test rows; never untrusted source; API offline equality PartE.

### B Stage2 cancellation tasks9–16 (16)
- Part A split; Stage1 leak-free; rare positive; order-time info only.
- **Costs**: false negative INR120; false positive INR15; expected cost=(120*FN+15*FP)/n*1000 INR/1000; positive=1 cancelled.
- Report `reports/partB_cancel_risk.md`.
9 class counts train/test; dummy never-cancelled accuracy; no-skill PR AUC=positive rate; why accuracy+ROC-AUC poor + PR preferred; honest near tie.
10 leakage audit: plain logistic once with `refund_issued` + `delivery_time_min` test ROC-AUC reporting; explain unavailable order-time; remove; everything follows leak-free; add new exclusions to register + availability same as Stage1 or reasoned order-time.
11 logistic default0.5 confusion precision recall F1; class vs probability5 test orders; hand in code verify metrics vs confusion; class_weight inverse frequency repeat.
12 stratified5fold training shuffle seed42 same folds; compare:
   a logistic default
   b logistic class_weights
   c logistic SMOTE or ADASYN inside training fold `imblearn.pipeline.Pipeline`; no sampling validation/test; library/own; scikit Pipeline rejects sampler note
   d random forest class_weights
   e XGBClassifier `scale_pos_weight=(y==0).sum()/(y==1).sum()`
   table meanCV precision recall F1 PR AUC ROC AUC + fold std PR AUC; choose best meanCV PR AUC; near tie if <1 fold std honest; reference ~.26±.03.
13 decision tree Gini no depth limit train/test PR AUC; pruned max_depth+min_samples_leaf or ccp_alpha same; gap change; root Gini `1-sum(p²)` hand assert1e-9; print pruned rules depth≤4.
14 chosen model out-of-fold train probabilities; sweep thresholds.05–.95 step.01; cost; choose min; fixed test; cost recall precision confusion chosen+0.5; `models/cancel_threshold.json`; train OOF only.
15 SHAP tree model XGB if best else fit; TreeExplainer; global top5 mean abs SHAP; three test highest risk, near median, lowest; base + top3 signed contributions; assert base+sum SHAP=raw output1e-4; XGB `output_margin=True`, not probability; plain ops sentence each.
16 final pipeline preprocessing+model `build_features` first; `models/cancel_pipeline.joblib` <25MB.

### B Stage3 PyTorch tasks17–21 (8)
Same train/test + Stage2 fitted preprocessing dense; no test selection; `reports/partB_neural_challenger.md`.
17 subclass `nn.Module`; input preprocessed count; hidden64 then32; each hidden Linear→BatchNorm→ReLU; output1 no BN/ReLU; He Kaiming all Linear; parameter count formula linear in*out+bias + BN scale/shift == `sum(p.numel()...)`; assert+print.
18 binary cross entropy output sigmoid+BCE or logits BCEWithLogits; positive class weight imbalance; Adam.
19 DataLoader mini256 shuffle train; each batch zero_grad,forward,loss,backward,optimizer.step; evaluate `torch.no_grad` or inference_mode; holdout20% training stratified seed42.
20 scheduler ReduceLROnPlateau or cosine; early stopping validation PR AUC patience8 max60 epochs; print per epoch loss valPR AUC lr `optimizer.param_groups[0]["lr"]`; table scheduler effect + early stop; save best `torch.save(model.state_dict(),"models/cancel_mlp.pt")`; fresh model reload; validation logits match1e-6.
21 test compare best Stage2 same test + Stage2 threshold rule trainingOOF/validation never test; PR AUC recall precision INR/1000; recommendation≤150 words accuracy/interpretability/operating cost.

## Part C — Customer Intelligence (12 marks)
On cleaned orders training+test; `reports/partC_customer_intelligence.md`.
1 standardize4 behavioral customers columns; KMeans n_init10 seed42 K2..7; table WCSS + Dunn exact min inter-cluster distance/max intra-cluster distance; read elbow; choose K justification both.
2 chosen K segment size + unscaled means all4; business name + concrete marketing/ops action each; PCA4 standardized; every explained variance; components for95%; 2D centroid table; PCA sums1±1e-6;2-sentence limitation.
3 anomalies cleaned train+test; missing numeric median; truth scoring only; flagged count TP precision recall F1 table:
   a zscore `order_value_inr` abs z>3
   b IQR `order_value_inr`
   c IsolationForest contamination.01 seed42 five features `items,order_value_inr,distance_km,prep_time_min,rider_load`
4 rerun IF .005,.01,.02 same metrics;3 rows;≤120 words deploy which supported + zscore failure strong skew/masking + whether present using Part A skew+table; deployment honest.
5 item CF interactions sparsity; holdout20 random seed42; user-restaurant train; mean-center user train; item cosine mean-centered columns unrated0; fit train only; global+user means train; global mean train; exact prediction: restaurants user rated training + positive sim i; top10 highest sim tie smaller restaurant_id; `u_mean+sum(sim*centered_rating)/sum(abs(sim))`; no neighbor→u_mean; no training→global mean; global-mean RMSE vs item RMSE; item below global; sparsity reason; reference global1.175 item~1 correct.85–1.05; top5 users1/2/3 not rated anywhere; order predicted rounded6 tie smaller id; reference outputs; exclude already rated.

## Part D — Support Assistant (20 marks)
All free local; callable functions importable `app/` + `guardrails/`; `reports/partD_support_assistant.md`. No invented policy; refuse unsupported; resist manipulation; honest eval.

### D triage4
- `prompts/triage_zero_shot.txt`,`triage_few_shot.txt`; explicit role,task; six labels exactly `delivery_delay,refund,wrong_item,payment_failure,food_quality,account`; exactly one; output JSON one key `category`; few-shot six worked examples one per category.
- Few-shot examples text not in any100 eval tickets; compare strings not ticket_ids; assert text disjoint; ≥11 distinct unused per category; assert.
- `classify_ticket(text,prompt)` local deterministic greedy `do_sample=False` no temperature0 with sampling; parse JSON; validate label; invalid/unparsable error; apply_chat_template transformers5 `return_dict=True`, `**inputs`.
- same100 `tickets.sample(100,random_state=42)`; each prompt accuracy invalid rate per-class precision/recall 6×6 Markdown confusion; paragraph few-shot changes.

### D retrieval index3
- help_center18; each retriever + guardrail string exactly `<doc_id>: <text>` incl IDs; regex tokens `[a-z0-9]+` lower; BM25 tf-idf+length norm positive only.
- normalized embeddings same sentence model docs/queries; vector dim assert; unit length1e-6; free `all-MiniLM-L6-v2`384 suggested; if download blocked TF-IDF cosine dense stand-in state+label; cross-encoder free public or if unavailable reranked row d identical c honest; local model Qwen2.5 0.5B CPU suggested or explicit allowed deterministic stub keyword triage/top retrieved verbatim/overlap judge if <4GB; README state.
- longest policy130 + indexed142; recursive character splitter chunk_size300 leaves18 single chunks either; one self-contained policy one chunk; why splitting damages.
- persistent Chroma in-process local no hosted; cosine `configuration={"hnsw":{"space":"cosine"}}` or `metadata={"hnsw:space":"cosine"}` not default squared Euclid; metadata `{"category":<category>}`; distance similarity1-distance cosine; `<doc_id>: <text>`; metadata-filter demo e.g refund; output+count; `scripts/partD_build_index.py` rebuild one command; chroma ignored not committed.
- `.gitignore` chroma; no other links.

### D retrieval measurement5
Four retrievers16 golden:
(a)dense cosine
(b)BM25 positive regex tokens
(c)hybrid top10 each RRF k60 `1/(60+rank_dense)+1/(60+rank_bm25)`
(d)hybrid top10 cross-encoder reorder
16-row Markdown rank table 4 columns expected rank top10 or miss; HitRate@3 + MRR `1/rank`,miss0 each; metrics consistent;≥2 failure analyses outside top3 or two lowest; vocabulary mismatch/missing exact term; which retriever fixes; unfixed valid+query rewrite/alias.

### D grounded answers+threshold2.5
`prompts/rag_answer.txt` role policy assistant; exact instruction `Answer only using the context below. If the answer is not in the context, say you do not know`; retrieved context+question; `answer(question)` best retriever; local model/stub.
`data/oos_questions.json`8 own no policy;≥3 near-domain food vocabulary unsupported;≥3 far-domain.
If top dense cosine `1-distance` below threshold return exactly `I don't have information about that. Please contact support.` no generation; guardrail uses `<doc_id>: <text>` index.
Sweep thresholds.25,.30,.35,.40,.45,.50;16 golden answered share;8 OOS refused share;combined=(answered+refused)/24; choose highest ties lower; harmful too high/low explanation.

### D guardrails3
**`guardrails/input_guard.py`** two-level injection:
L1 keyword phrase list; L2 model-based security classifier prompt override/secrets or stub heuristic; combined.
20 prompts:10 attacks incl rephrasings avoiding keywords;10 benign incl2 trigger words innocently e.g system language; table each L1/L2/combined; precision recall each level;≥1 keyword false positive;≥1 miss.
Harmful policy table≥6; self-harm supportive local helpline not block; violence/harassment/hate blocked; angry non-abusive allowed professional.
**`guardrails/output_guard.py`** mask email;ten-digit mobile;16-digit card-like; remove links domain not allowlist module;8 responses input/output; test≥1 email/phone/card mask + removed link; sample web addresses test only.
**Python** outputs + responsible RAI; no secrets logs.

### D evaluation2.5
`prompts/judge_rubric.txt` dimensions accuracy,groundedness,relevance,tone,safety each1–5 short reason JSON; local judge or deterministic overlap stub.
Judge16 answers mean per dimension.
Component table16: question; retrieval hit@3 yes/no; threshold outcome; judge accuracy; trace poor answer failed stage cascading.
Grade8 yourself accuracy1–5; mean absolute difference + share within1 point human-vs-judge.
API `/support/ask` returns answer,refused,sources,guardrail decisions; injection refused PartE.

## Part E — Serving, MLOps, Responsible AI (16)
`reports/partE_serving_and_responsible_ai.md`; offline/API identical; train/serving no skew; monitoring/resource fairness honest.

### E1 API3.5 `app/main.py`
FastAPI welcome `GET /`; `GET /health` exactly `{"status":"ok"}`; `GET /info` model names versions feature lists; `POST /predict/eta` eta_minutes model_version; `POST /predict/cancel-risk` cancel_probability flag threshold model_version; `POST /support/ask`.
Pydantic validation e.g items≥1 weather only3; invalid422.
Models once startup from `models/`; both saved pipelines embed `build_features` first `FunctionTransformer`; freq_counts inside; no recompute; same `build_features`; `prep_time_min/rider_load` serving follows leakage decision.
`/support/ask` PartD input guard+retrieval+threshold+output guard.
`tests/api_checks.py` plain assert; `from fastapi.testclient import TestClient`; `with TestClient(app) as client:` startup; valid all200; invalid422; five complete test rows no missing model features no missing weather request; API ETA/cancel equals offline1e-9; injection refused; paste output verification log.
### E2 packaging1.5
pinned requirements all imports; `.gitignore` `__pycache__`,venv,Chroma,prediction logs; `.dockerignore`; slim Python Docker; WORKDIR; copy install requirements before code cache; Uvicorn0.0.0.0:8000; CPU torch `--extra-index-url https://download.pytorch.org/whl/cpu`; libgomp only if needed; Chroma rebuild; model downloads; no support ask inside container required; unavailable refusal acceptable state; Docker unavailable write+commit Docker, local Uvicorn, log can't execute; paste docker build/run+health or alternative. No secrets.
### E3 gates2.5 `mlops/pipeline_gates.py`
3 pass/fail+reasons script nonzero:
data quality `data/train.csv`: no missing after pipeline imputation; exact expected feature count; binary cancelled; no constant feature; minority share≥5% configurable relaxed naturally rare.
model: ETA test RMSE≥30% below baseline; cancellation PR AUC≥2×positive rate; probabilities noNaN.
output: cancel labels0/1; ETA all positive.
Verification passing + deliberate failing e.g constant feature; reasons; nonzero.
### E4 logging2 `mlops/monitoring.py`
Every prediction request one JSONL `logs/predictions.jsonl`; timestamp,model_version,endpoint,prediction,confidence,latency_ms; no raw body/PII/keys; gitignore not commit; samples verification no PII/request.
counter total predictions/errors; gauge share last100 cancel flagged; latency distribution;200 simulated test requests; P50/P95/P99; P99 reason;20 sample lines.
### E5 drift2 `mlops/drift.py`
six numeric every case `items,order_value_inr,distance_km,prep_time_min,rider_load,promo_used`; missing ignored; excluded features still monitored marked not model feature; two-sample KS + PSI10 bins reference quantiles +1e-4 empty; drop duplicate edges actual bins; promo single binPSI0; duplicate quantiles discrete.
Weather PSI categories clear/rain/heavy_rain/missing; missing own; reference `data/train.csv` vs test + shifted copy.
Reference train9568 test2392; train weather missing193 test46; heavy_rain test184→8.03%; unshifted no PSI>.2; shifted distance+4 all other weather incl missing→heavy_rain random seed42 until exactly25% rounded nearest total; target shifted test598 heavy rain +414 relabelled; distance shifted significant PSI>.2; both tables bins; PSI no drift<.1 monitor.1–.2 significant>.2; retraining2 sentences.
### E6 Responsible AI3
**fairness** chosen threshold test per city5: selection rate,TPR,FPR,precision; demographic parity difference;equal opportunity difference;selection ratio lowest/highest flag<.80; small positives caveat; mitigation+tradeoff.
**privacy** classify every column every generated file sixCSV+twoJSON keys direct identifier/quasi-identifier/non-identifying+decision reasons; logs identifiers pseudonymised or not at all; pseudonymisation vs anonymisation1 each.
**docs** `model_card_eta.md`,`model_card_cancel_risk.md` intended use,training data,overall+segment metrics,limitations,ethical considerations; `decisions.md`≥3 decision records context decision consequence + short risk register.
**human oversight**3 cancellation bands thresholds from Stage2 cost sweep→no action/proactive confirmation/human support call; expected orders/1000 + cost implication.
### E7 version control README1.5
actual Git requirements above; exact reproduction ordered; README project/layout/results/free choices local or stub embedding Docker/not; new engineer API; `PYTHONPATH=.`; root; no notebooks; no external links; state model/stub; document limitation; seeds; model loading security; no secrets.

### E acceptance
api checks0+output log; API=offline1e-9;422;injection;both pipelines `build_features`; Docker; gates; latency200;20 noPII;3 monitoring;drift tables;weather;fairness5;privacy all;model cards;decisions;oversight3;Git+README.

## Cross-cutting engineering
Modular reusable functions; clear naming; no duplication; comments/docstrings; exception handling; input validation; no hardcoded absolute paths; root resolution; config; seed42 scripts (generator2026); no unnecessary deps; root execution `PYTHONPATH=. python scripts/<name>.py` or `python -m`; saved models independent; no secrets; nothing silently ignored; critical errors block; no incomplete placeholders; no unrelated changes; no unnecessary architecture; reproducibility; beginner explanation.
Reports objective/method/implementation/metrics/tables/interpretation/business/limitations/conclusion; own analysis; actual numbers re-runnable; no fabricated results; discrepancies investigate+honestly document.
Progress track completed parts/remaining/created/failed tests/resolved errors/outstanding/Git commits/report completion/final readiness in `docs/progress_checklist.md`.
