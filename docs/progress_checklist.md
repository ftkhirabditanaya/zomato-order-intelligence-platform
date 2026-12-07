# Project Progress Checklist

Update after every significant milestone. Statuses: `NOT STARTED`, `IN PROGRESS`, `IMPLEMENTED`, `TESTED`, `VERIFIED`.

## Status summary
| Item | Status |
|---|---|
| Complete PDF read (35/35 pages) | VERIFIED |
| PDF input fallback local extraction | VERIFIED |
| Requirement extraction | VERIFIED docs/requirements_checklist.md |
| Complete file checklist | VERIFIED docs/requirements_checklist.md |
| Inspect working directory | VERIFIED empty initially |
| Python/Git/terminal/package inspection | VERIFIED |
| Phased roadmap | VERIFIED |
| Part A Task1 repository+unchanged generator+outputs | VERIFIED + committed `604c5e6` |
| Part A complete Tasks2–8 + `scripts/partA_clean_and_audit.py` | VERIFIED |
| Part B Stage1 ETA Milestones1–3 + M4 complete | Milestone1 VERIFIED; Milestone2 VERIFIED; Milestone3 regularisation+full-rank VERIFIED; M4 Phase1 Random Forest + Phase2 XGBoost + Phase3 seven-model comparison/docs VERIFIED; M4 complete; M5–M8 not started |
| Part B Stage2 cancellation | NOT STARTED |
| Part B Stage3 PyTorch | NOT STARTED |
| Part C customer intelligence | NOT STARTED |
| Part D support assistant | NOT STARTED |
| Part E serving/MLOps/RAI | NOT STARTED |
| Fresh-clone day20 | NOT STARTED |
| Final submission readiness | NOT STARTED |

## Part A
- Task1 create repo required layout + unchanged generator + eight outputs + README data dictionary: **VERIFIED**; commit `604c5e6`.
- Task2 `clean_orders` four ordered steps + missing log: **VERIFIED**; reference counts 12400→12000→12000→12000→11960; missing 1245→1200→1440→1440→1437.
- Task3 assertions + cleaned count: **VERIFIED**; `assert_clean_orders` called; cleaned count 11960; full clean-checkout Part A script acceptance verified.
- Task4 80/20 seed42 stratified + outliers + imputation: **VERIFIED**; train9568/test2392; train outliers124/test30; zero missing after; train-only.
- Task5 merged + pandas + NumPy: **VERIFIED**; named indicators no left_only; max diff1.42108547152e-14.
- Task6 EDA: **VERIFIED**; skewness/log; top3 correlations; four-dimension quality table.
- Task7 four hypothesis tests: **VERIFIED**; H0/H1/statistic/p/alpha/decision + business; Shapiro/Mann-Whitney; Kruskal-Wallis; chi-square observed+expected; 95% CI + TypeI/II.
- `scripts/partA_clean_and_audit.py`: **VERIFIED**; `src/cleaning.py`: **VERIFIED**.
- Milestone1 created `src/features.py`, `tests/test_features.py`, `reports/partB_eta_model.md`.
- `reports/partA_data_audit.md`: **VERIFIED**; objective/method/implementation/metrics/tables/interpretation/business/limitations/conclusion; actual outputs.
- `reports/partB_eta_model.md`: Milestone1 **VERIFIED**; later model results pending; no fabricated metrics.

## Part B
- Stage1 Milestone1 `src/features.py::build_features` + `tests/test_features.py` + `reports/partB_eta_model.md`: **VERIFIED**; 14 passed. Stage1 Milestone2 reusable preprocessing + baseline + LinearRegression + KNN + `scripts/partB_eta_regression.py` + `tests/test_preprocessing.py`: **VERIFIED**; 17 passed +1 expected unknown-category warning. Stage1 Milestone3 `scripts/partB_eta_regularisation.py` + `tests/test_regularisation.py`: **VERIFIED**; Ridge/Lasso/ElasticNet; full-rank 33/33; actual report; 10 passed. Stage1 M4 Phase1 `scripts/partB_eta_trees.py` + `tests/test_trees.py`: **VERIFIED**; RandomForest OOB + validation + impurity + permutation; actual; 9 passed. Stage1 M4 Phase2 `scripts/partB_eta_xgboost.py` + `tests/test_xgboost_trees.py`: **VERIFIED**; XGBoost3.0.5 early stopping; actual; 10 passed. M4 Phase3 `tests/test_m4_comparison.py`: **VERIFIED**; M4 Phase3 VERIFIED + M4 complete. **M5** hyperparameter tuning + `experiment_log.csv`, **M6** final selection + test evaluation, **M7** residual/segment analysis, **M8** artifact: **NOT STARTED**. `models/eta_pipeline.joblib` **NOT STARTED**.
- Stage2 tasks9–16 + imblearn + XGBoost + SHAP + threshold + model + report: **NOT STARTED**.
- Stage3 tasks17–21 + `CancelMLP` + checkpoint + report: **NOT STARTED**.

## Part C
- `scripts/partC_customer_intelligence.py` + `reports/partC_customer_intelligence.md`: **NOT STARTED**.

## Part D
- prompts + `app/` callables + `guardrails/` + `scripts/partD_build_index.py` + `data/oos_questions.json` + `reports/partD_support_assistant.md`: **NOT STARTED**.
- Chroma rebuild + 16 golden + 100 ticket +20 guardrail +8 OOS +8 human-vs-judge verification: **NOT STARTED**.

## Part E
- `app/main.py` + `tests/api_checks.py`: **NOT STARTED**.
- packaging Docker + pinned requirements: **NOT STARTED**.
- `mlops/` gates/monitoring/drift: **NOT STARTED**.
- `docs/` model cards/decisions/verification: **NOT STARTED**.
- `reports/partE_serving_and_responsible_ai.md`: **NOT STARTED**.

## Created files
- `.gitignore`
- `data/generate_data.py`
- generated `data/{restaurants.csv,customers.csv,orders.csv,anomaly_truth.csv,interactions.csv,tickets.csv,help_center.json,golden_set.json}`
- Part A `data/{train.csv,test.csv,train_imputed.csv,test_imputed.csv}`
- `README.md`
- `requirements.txt`
- `docs/requirements_checklist.md`
- `docs/progress_checklist.md`
- required empty scaffold dirs `src scripts reports experiments models prompts app guardrails mlops tests docs logs chroma_store`

## Failed tests / resolved errors
| Failure | Cause | Fix | Status |
|---|---|---|---|
| read PDF tool error `this model does not support pdf input` | model lacks PDF input | local PyMuPDF extract all35; read chunks; verify boundaries/generator | RESOLVED |
| missing `imbalanced-learn,xgboost,shap,chromadb,rank_bm25,nltk,pypdf` | not installed current env | require before next milestones; own BM25 allowed; pypdf not project need | OUTSTANDING env |
| no `gh` | GitHub CLI unavailable | used existing Git credential manager for GitHub API + `git push`; no token printed/stored | RESOLVED |
| my verification one-liner `ValueError Buffer wrong number dimensions` | verification command misuse; generator ok | simpler checks | RESOLVED |
| Milestone1 first smoke `AttributeError 'str' object has no attribute any` | removed day-first mask while simplifying parser | restored `day_first_mask`; rerun | RESOLVED |
| Milestone1 `ValueError cannot convert NA to integer` | nullable pd.NA weather `.eq('rain').astype(int)` | `.fillna(False)` before int; missing not rain | RESOLVED |
| Milestone1 incorrect restaurant test expectation | assumed restaurant1 South Indian; actual Desserts | corrected test to actual source; rerun 14 passed | RESOLVED |
| no Git repo initially | empty working directory | `git init -b main` | IN PROGRESS |

## Environment
Python3.11.0; pip26.1.2; Git2.56.0.windows.1; PowerShell5.1.26100.9818; Windows_NT; no GitHub CLI; no HF cache; public Git remote `origin` `https://github.com/ftkhirabditanaya/zomato-order-intelligence-platform.git`; no defaultBranch configured initially; global user `ftkhirabditanaya` + configured email (not secret).

## Git history
Real local commits on `main`; actual hashes/count/dates come from `git log`; no backdating/artificial. First commit `604c5e6` `Create reproducible synthetic data generator`. Final requirement ≥12 meaningful commits across≥8 actual days Dec1–20 2026 cannot be proven in single session on Dec4; verify `git log` day20.

## Reports
All seven Part reports + three model docs + decisions + verification log **NOT STARTED**. No metrics fabricated. Part A reference counts verified; final numbers must come from scripts.

## Outstanding issues
- Public GitHub repository `ftkhirabditanaya/zomato-order-intelligence-platform` created and `main` pushed; no credentials committed.
- 8-day Git history requires work across actual calendar days; no falsified dates.
- Missing required packages must be installed + pinned before respective milestones.
- Local LLM/Chroma/embedding availability unknown; allowed explicit fallbacks require testing.
- Docker availability unknown; verify or record allowed limitation.
