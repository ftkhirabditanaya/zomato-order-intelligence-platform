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
| Part A Task2 ordered cleaning + Task3 assertions | Task2 VERIFIED; Task3 TESTED, full clean-checkout Part A script pending |
| Part B Stage1 ETA | NOT STARTED |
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
- Task3 assertions + cleaned count: **TESTED**; `assert_clean_orders` called; cleaned count 11960; full clean-checkout Part A script acceptance pending.
- Task4 80/20 seed42 stratified + outliers + imputation: **NOT STARTED**.
- Task5 merged + pandas + NumPy: **NOT STARTED**.
- Task6 EDA: **NOT STARTED**.
- Task7 four hypothesis tests: **NOT STARTED**.
- `scripts/partA_clean_and_audit.py`: **NOT STARTED**; `src/cleaning.py`: **VERIFIED**.
- `reports/partA_data_audit.md`: **IN PROGRESS**; cleaning-step table verified; full audit pending Tasks4–8.

## Part B
- Stage1 tasks1–8 + `src/features.py` + `scripts/partB_eta*` + experiment log + model + report: **NOT STARTED**.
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
| no `gh` | GitHub CLI unavailable | local git; user public remote pending | OUTSTANDING submission |
| my verification one-liner `ValueError Buffer wrong number dimensions` | verification command misuse; generator ok | simpler checks | RESOLVED |
| no Git repo initially | empty working directory | `git init -b main` | IN PROGRESS |

## Environment
Python3.11.0; pip26.1.2; Git2.56.0.windows.1; PowerShell5.1.26100.9818; Windows_NT; no GitHub CLI; no HF cache; no Git remote; no defaultBranch configured; global user `ftkhirabditanaya` + configured email (not secret).

## Git history
Real local commits on `main`; actual hashes/count/dates come from `git log`; no backdating/artificial. First commit `604c5e6` `Create reproducible synthetic data generator`. Final requirement ≥12 meaningful commits across≥8 actual days Dec1–20 2026 cannot be proven in single session on Dec4; verify `git log` day20.

## Reports
All seven Part reports + three model docs + decisions + verification log **NOT STARTED**. No metrics fabricated. Part A reference counts verified; final numbers must come from scripts.

## Outstanding issues
- Public GitHub remote must be created by user; no credentials used/needed in repo.
- 8-day Git history requires work across actual calendar days; no falsified dates.
- Missing required packages must be installed + pinned before respective milestones.
- Local LLM/Chroma/embedding availability unknown; allowed explicit fallbacks require testing.
- Docker availability unknown; verify or record allowed limitation.
