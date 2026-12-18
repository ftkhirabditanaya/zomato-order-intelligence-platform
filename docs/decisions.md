# Part E Task 6(iii) ? Decision Records and Risk Register

## Decision Record 1 ? Cancellation model and threshold

- **Context:** Part B compared logistic (default/balanced/SMOTE), random forest, and XGBoost for cancellation prediction (rare positive ~6.5%). The business cost model treated false negatives (missed cancellation) as INR 120 and false positives (unnecessary proactive contact) as INR 15.
- **Decision:** Select `logistic_default` (best CV PR-AUC 0.262072 among candidates; near-tie with others reported honestly) and set operating threshold to `0.13` by minimum expected cost on training out-of-fold predictions (sweep 0.05..0.95 step 0.01, no test tuning).
- **Consequence:** Test recall improved from 0.083 (threshold 0.5) to 0.510 (0.13) with lower expected cost but more false positives; requires human/support action policy and monitoring to manage FP burden.

## Decision Record 2 ? ETA final model selection

- **Context:** Part B evaluated linear/Ridge/Lasso/ElasticNet/KNN/RF/XGBoost. M5 tuning selected Lasso alpha by training-only CV; test used once for final evaluation.
- **Decision:** Keep Lasso (`alpha=0.01873817422860383`) as final ETA model and ship saved pipeline (`eta_pipeline.joblib`) with embedded `build_features` and train frequency counts.
- **Consequence:** Simple, interpretable linear model met target (RMSE 4.9069 min, 66.73% below baseline) with segment caveats (missing distance/Pune/long distance worse); avoids overfitting seen in RF and keeps serving/training parity.

## Decision Record 3 ? Privacy-safe prediction logging

- **Context:** E4 required JSONL prediction logs for every prediction request. Logs can leak PII if request bodies or support text are stored.
- **Decision:** Log only safe metadata/summaries (timestamp, model_version, endpoint, safe prediction summary, confidence, latency_ms). Do not log raw request bodies, identifiers, support questions, retrieved policy text, or secrets. For 422 validation failures log null prediction/confidence and no payload. IDs are not stored at all; future linkage would require controlled pseudonymised tokens.
- **Consequence:** Observability is available without storing personal data, but debugging specific user requests requires separate controlled tracing; this is an acceptable privacy tradeoff.

## Decision Record 4 ? Release gates before deployment

- **Context:** Model/data/output regressions can silently break serving quality.
- **Decision:** Implement E3 release gates (`mlops/pipeline_gates.py`) for data quality, model quality, and output contract with non-zero exit on failure; require passing/failing evidence in verification log.
- **Consequence:** Bad data/model/output changes are blocked early; gates must be maintained as schemas/threshold policies evolve.

## Risk register (short)

| Risk | Potential impact | Mitigation | Residual risk |
|---|---|---|---|
| Data drift (distance/weather/source changes) | ETA/cancel predictions degrade silently | E5 PSI/KS drift report, monitor thresholds, retrain rule, release gates | Drift can occur in unmonitored features or between windows |
| False positives in cancel-risk flagging | Unnecessary customer contact; cost and annoyance | Cost-based threshold, 3-band human oversight, monitor FP/precision by segment | FP burden remains (230 FP on test at 0.13) |
| False negatives in cancel-risk flagging | Missed cancellation/rider dispatch waste | Threshold tuned for FN cost; human support for high-risk band | FN still 77 on test; rare-event uncertainty |
| PII leakage through logs/debugging | Privacy/compliance harm | No raw bodies/IDs/questions in logs; privacy inventory; gitignore logs | Future debugging may tempt unsafe logging without review |
| Segment unfairness / instability | Unequal treatment or poor quality for some cities/segments | Per-city fairness audit, segment metrics, human review, monitoring | Small per-city positive counts; selection ratio below 0.80 needs ongoing review |
| Training-serving skew | Wrong predictions in production | Shared `build_features` in saved pipelines, API checks, release gates | New fields/features can reintroduce skew if pipeline contract changes |
