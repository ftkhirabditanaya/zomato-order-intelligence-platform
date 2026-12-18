# Part E Task 6 ? Responsible AI

## Scope
E6 only: fairness analysis, privacy inventory, model cards/decision records, and human oversight policy. No model retraining, threshold changes, or E7 work.

## E6(i) Fairness analysis (cancel-risk, test set)

- Model: `models/cancel_pipeline.joblib` (`cancel-pipeline-m5-m16-v1`)
- Chosen threshold: `0.13` (from `models/cancel_threshold.json`; minimum expected cost on training OOF predictions, sweep 0.05..0.95 step 0.01, no test tuning)
- Evaluation data: original held-out `data/test.csv` (2,392 rows; 157 positives / 2,235 negatives; positive rate 6.56%)
- Script: `python scripts/partE_e6_fairness.py`

### Per-city fairness table (all 5 cities)
| City | n | positives | negatives | predicted positive | TP | FP | FN | TN | Selection rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 485 | 67 | 14 | 53 | 19 | 432 | 0.129344 | 0.424242 | 0.109278 | 0.208955 |
| Delhi | 450 | 25 | 425 | 48 | 11 | 37 | 14 | 388 | 0.106667 | 0.440000 | 0.087059 | 0.229167 |
| Hyderabad | 426 | 29 | 397 | 52 | 17 | 35 | 12 | 362 | 0.122066 | 0.586207 | 0.088161 | 0.326923 |
| Mumbai | 525 | 29 | 496 | 87 | 18 | 69 | 11 | 427 | 0.165714 | 0.620690 | 0.139113 | 0.206897 |
| Pune | 473 | 41 | 432 | 56 | 20 | 36 | 21 | 396 | 0.118393 | 0.487805 | 0.083333 | 0.357143 |

### Aggregate fairness measures
- Demographic parity difference (max-min selection rate): **0.059048** (Mumbai 0.165714 ? Delhi 0.106667)
- Equal-opportunity difference (max-min TPR): **0.196447** (Mumbai 0.620690 ? Bengaluru 0.424242)
- Selection ratio (lowest/highest selection rate): **0.643678** (Delhi/Mumbai). **Flag: below 0.80 = YES**.

### Interpretation (honest)
The selection ratio is below 0.80 (flagged), and TPR varies materially across cities (0.424?0.621). However, positive counts per city are small (25?41), so TPR/precision are unstable and can move with a few cases. The demographic parity gap is modest (5.9 percentage points), but Mumbai has both the highest selection rate and highest FPR, while Delhi has the lowest selection rate. These results indicate potential disparity risk but do **not** prove unfairness or intent; they require monitoring with more data and confidence intervals before any production decision.

### Mitigation + trade-off
- **Mitigation:** add city-segment monitoring and calibrate/validate thresholds with a larger recent sample (or apply a constrained post-processing threshold review per city) before deployment; keep human review for flagged actions.
- **Trade-off:** per-city calibration/threshold adjustment can reduce selection/TPR gaps but may reduce overall cost-optimality, increase operational complexity, and can still overfit small city samples if done without sufficient data.

## E6(ii) Privacy inventory
- Full inventory: `docs/privacy_inventory.md` (every column of 6 generated CSV files + every key of 2 generated JSON files).
- Generated files covered: `restaurants.csv`, `customers.csv`, `orders.csv`, `anomaly_truth.csv`, `interactions.csv`, `tickets.csv`, `help_center.json`, `golden_set.json`.
- Logging decision: prediction logs store **no direct identifiers and no raw request bodies** at all; only safe metadata/prediction summaries. Current E4 logs contain no request bodies/PII (verified by tests/demo scan).
- Definitions: Pseudonymisation replaces an identifier with a separate token (e.g., keyed hash) so linkage is possible only with additional controlled information. Anonymisation irreversibly transforms data so individuals cannot be identified directly or indirectly by reasonable means. Pseudonymisation is not anonymisation because keyed/linkable data can still be re-identified by holders of the linkage information.

## E6(iii) Model cards and decisions
- `docs/model_card_eta.md` ? intended use, training data, overall metrics (RMSE 4.906882, MAE 3.530119, R2 0.889316; 66.73% below baseline), segment metrics (city/distance), limitations, ethics.
- `docs/model_card_cancel_risk.md` ? intended use, training data, overall metrics (PR-AUC 0.338819, ROC-AUC 0.805475, threshold 0.13 confusion/precision/recall), per-city segment metrics, limitations, ethics.
- `docs/decisions.md` ? 4 decision records (cancel model+threshold, ETA model selection, privacy-safe logging, release gates) each with context/decision/consequence, plus short risk register.

## E6(iv) Human oversight policy

### Band derivation (from Part B Stage 2 cost sweep / saved threshold)
- Cost model: FP = INR 15 (unnecessary proactive contact), FN = INR 120 (missed cancellation / wasted dispatch) (from threshold artifact and Part B report).
- OOF sweep (train, 5-fold, seed 42) minimum expected cost at **0.13** (cost 5684.57 per 1,000 orders; recall 0.463; precision 0.236; FP 938; FN 336; TP 290; TN 8004). This is the no-action/action boundary.
- Upper boundary **0.30** is a higher-precision sweep point (OOF precision 0.430, recall 0.177; cost 6689.49 per 1,000; FP 147; FN 515) used to reserve costly human support for higher-risk cases.
- Boundaries make every order fall into exactly one band: `p < 0.13`, `0.13 <= p < 0.30`, `p >= 0.30`.

### Three-band policy table (expected volumes from actual test-set probabilities)
| Band | Probability rule | Action | Test count (n=2392) | Expected per 1,000 orders | Cost implication / assumption |
|---|---|---|---:|---:|---|
| Low | `p < 0.13` | No action | 2082 | 870.40 | No proactive contact cost. Residual FN risk remains (model misses some cancellations below threshold); monitored via drift/gates. |
| Medium | `0.13 <= p < 0.30` | Proactive confirmation message | 232 | 96.99 | Low-cost intervention. Assumed FP contact cost ~INR 15/order contacted; avoids some FN cost (INR 120) when confirmation prevents cancellation. Net benefit depends on confirmation effectiveness. |
| High | `p >= 0.30` | Human support call | 78 | 32.61 | Higher-cost human intervention reserved for highest-risk orders. Assumption: human call/handling cost is higher than message but justified by higher precision (0.43 OOF at 0.30) and larger prevented-FN value; requires human judgement, no automatic punitive action. |

### Notes / assumptions
- Volumes are estimated from the held-out test-set score distribution at the saved model threshold boundaries; production volumes will vary with drift.
- Cost implications use the project?s stated FP/FN costs; human support call cost is not separately measured in the dataset and is described qualitatively as higher-cost than confirmation.
- Automated risk scores support prioritization only; they do not trigger automatic punitive decisions.

## Limitations
- Fairness metrics are based on small per-city positive samples (25?41 positives); uncertainty is high.
- No causal fairness claims; no demographic attributes beyond city were available/used.
- Cost-sweep boundaries are evidence-based but simplified; real contact effectiveness/call costs require operational measurement.
