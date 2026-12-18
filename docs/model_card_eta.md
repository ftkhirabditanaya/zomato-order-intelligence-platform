# Model Card ? ETA Prediction (`eta_pipeline.joblib`)

## Intended use
- **Purpose:** Predict food-delivery ETA (`delivery_time_min`) for an order at order-time to support customer ETA display and operational planning.
- **Intended users:** Internal product/ops/support systems and the capstone FastAPI service (`/predict/eta`).
- **Not for:** driver punishment, automated guarantees, or causal attribution; not for use outside the synthetic-data capstone context without real-data validation.

## Training data
- Source: synthetic Zomato-style generated dataset (`data/generate_data.py`, seed 2026) after Part A cleaning/split.
- Training: `data/train.csv` (9,568 rows). Held-out test: `data/test.csv` (2,392 rows, untouched for final evaluation).
- Target: `delivery_time_min` (minutes). Leakage columns excluded (`order_id`, `cancelled`, `refund_issued`, `delivery_time_min`, raw `order_ts` replaced by hour features). `customer_id` excluded as identifier. `is_value_outlier` diagnostic excluded from model.
- Feature pipeline: `build_features` (order-time safe; train frequency counts embedded in pipeline) + median/mode imputation + scaling + one-hot encoding. Model features (15 numeric + 5 categorical): items, order_value_inr, distance_km, prep_time_min, rider_load, promo_used, rating, avg_prep_min, price_tier, restaurant_frequency, hour, is_peak_hour, hour_sin, hour_cos, distance_rain_interaction, city, weather, payment_mode, cuisine, distance_bin.

## Overall metrics (actual)
- Baseline (train-mean predictor): test RMSE 14.749624 minutes.
- Final selected model: Lasso (`alpha=0.01873817422860383`), selected by training-only CV (5-fold, seed 42) in M5.
- Test (held out, used once for final evaluation): RMSE **4.906882 min**, MAE **3.530119 min**, R? **0.889316**.
- Improvement vs baseline RMSE: **66.73%** (>=30% target met).
- Validation (tuning reference, not test): RMSE 4.767394 min.

## Metrics by segment (actual test set)
City-wise RMSE (n):
- Bengaluru: 4.669964 (518)
- Delhi: 4.663566 (450)
- Hyderabad: 4.918246 (426)
- Mumbai: 4.803953 (525)
- Pune: 5.457704 (473) ? least reliable city.

Distance-band RMSE / residual std (n): short <=3km 3.588124 / 3.590 (950); medium (3,7] 4.186757 / 4.187 (1021); long >7km 5.571151 / 5.573 (330); missing-distance 13.757298 / 13.829 (91, separate bucket, not imputed for segment reporting). Least reliable distance segment: missing distance.

## Limitations
- Trained on synthetic data; real-world drift, road events, and operational changes are not represented.
- Missing distance rows have materially worse error (RMSE 13.76) and should receive conservative ETA handling.
- Performance varies by segment (Pune and long/missing-distance worse).
- `prep_time_min` and `rider_load` are used as order-time available features per Part B assumption; production must confirm availability.
- Residual/error metrics are averages; individual predictions can be off by more.

## Ethical considerations
- Communicate ETAs as estimates; avoid overconfident promises for high-uncertainty segments (missing distance/long distance/Pune).
- Monitor segment performance and drift (E5) before retraining/deploying changes.
- Do not use ETA predictions for punitive rider decisions without human review and additional evidence.
- Logs must not contain PII/request bodies (E4/E6 privacy controls).
