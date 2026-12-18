# Model Card ? Cancellation Risk (`cancel_pipeline.joblib`)

## Intended use
- **Purpose:** Estimate order cancellation probability at order-time to prioritize proactive confirmation/support.
- **Intended users:** Internal operations/support workflows and capstone FastAPI service (`/predict/cancel-risk`).
- **Not for:** automatic punitive action against customers/riders/restaurants; not a fraud accusation; not for real-world deployment without validation.

## Training data
- Source: synthetic Zomato-style generated dataset (`data/generate_data.py`, seed 2026) after Part A cleaning/split.
- Training: `data/train.csv` (9,568 rows; cancellation rate 6.54%). Test: `data/test.csv` (2,392 rows; 157 positives / 2,235 negatives, 6.56% positive).
- Target: `cancelled` (1=cancelled, 0=not cancelled). Leakage excluded: `order_id`, `delivery_time_min`, `refund_issued`, raw `order_ts` replaced; identifiers excluded from model.
- Feature pipeline: same order-time `build_features` + imputation/scaling/one-hot. Saved model: logistic regression pipeline (`cancel-pipeline-m5-m16-v1`) with threshold `0.13` chosen by minimum expected business cost on training OOF predictions (sweep 0.05..0.95 step 0.01; no test tuning).

## Overall metrics (actual, test set)
- Baseline positive rate / no-skill PR-AUC reference: 0.065635.
- PR-AUC: **0.338819** (>= 2x positive rate requirement met).
- ROC-AUC: **0.805475**.
- At chosen threshold 0.13 (test): confusion [[TN=2005, FP=230],[FN=77, TP=80]], precision 0.258065, recall 0.509554, F1 0.342612, accuracy 0.871656, expected-cost-style FP/FN tradeoff lower than 0.5 threshold.
- At 0.5 (reference): confusion [[2228,7],[144,13]], precision 0.65, recall 0.082803, F1 0.146893, accuracy 0.936873 (higher accuracy but misses most cancellations).

## Metrics by segment (actual test set, city; threshold 0.13)
| City | n | positives | negatives | predicted positive | TP | FP | FN | TN | selection rate | TPR | FPR | precision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 485 | 67 | 14 | 53 | 19 | 432 | 0.129344 | 0.424242 | 0.109278 | 0.208955 |
| Delhi | 450 | 25 | 425 | 48 | 11 | 37 | 14 | 388 | 0.106667 | 0.440000 | 0.087059 | 0.229167 |
| Hyderabad | 426 | 29 | 397 | 52 | 17 | 35 | 12 | 362 | 0.122066 | 0.586207 | 0.088161 | 0.326923 |
| Mumbai | 525 | 29 | 496 | 87 | 18 | 69 | 11 | 427 | 0.165714 | 0.620690 | 0.139113 | 0.206897 |
| Pune | 473 | 41 | 432 | 56 | 20 | 36 | 21 | 396 | 0.118393 | 0.487805 | 0.083333 | 0.357143 |

Aggregate fairness (test): demographic parity difference 0.059048; equal-opportunity difference 0.196447; selection ratio 0.643678 (below 0.80 flag). Small positive counts per city (25?41) make TPR/precision unstable.

## Limitations
- Synthetic data; rare positive class; small per-city positive counts limit fairness certainty.
- Threshold/costs are business assumptions (FP=INR 15, FN=INR 120) and may not match production.
- Calibration and subgroup stability are not guaranteed; selection ratio is below 0.80 but sample sizes are small.
- Model uses order-time features only; no post-outcome leakage.

## Ethical considerations
- Use scores for prioritization/support, not automatic punitive action.
- Human review required for high-impact actions (see oversight policy).
- Monitor false positives by city/segment; investigate before threshold changes.
- Do not log PII or raw request bodies; follow privacy inventory decisions.
