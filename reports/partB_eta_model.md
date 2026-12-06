# Part B Stage 1 — ETA Regression

## Milestone 1 only: feature engineering and leakage prevention

**Scope.** No estimator has been trained in this milestone. No test-set evaluation has been performed. No model artefact has been created. Later-model sections are explicitly **pending Milestone 2+**. Part A data and history are unchanged.

## Feature-engineering overview

`src/features.py::build_features(df, freq_counts)` returns a copy with same rows, no row multiplication, original index preserved where practical, no input mutation, no target use. It works on training, validation, test, and new raw rows and is suitable as:

```python
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
```

`freq_counts` is passed externally and will be embedded in saved pipeline. No `freq_counts` is recomputed inside `build_features`.

### Restaurant information

Loads existing `data/restaurants.csv`; project-root path; no paid service/global mutable state. `restaurant_id` normalised integer-like for join. Safe `how="left"`, deduplicated unique `restaurant_id`, no unmatched row removal, no duplicate ambiguous restaurant columns. Joins `cuisine`, `rating`, `avg_prep_min`, `price_tier`. Unknown `restaurant_id` => `restaurant_frequency=0`, restaurant attrs remain `NaN`; `NaN`/invalid `restaurant_id` safe no drop. Later preprocessing imputes categorical/numeric inside pipeline (not in Milestone 1); no silent stats now. `restaurants.csv` is required existing Part A input; `freq_counts` not recomputed from incoming.

### `freq_counts`

`train["restaurant_id"].value_counts().to_dict()` once from complete **original `data/train.csv`** training set, never validation/test/incoming, never target. Known ID maps training count; unseen=0; no target encoding. `restaurant_id` retained but later excluded model feature; frequency numeric feature retained.

## Features created

| Feature | Formula / behavior | Why useful |
|---|---|---|
| `hour` | `order_ts.dt.hour`; known formats explicit; no silent missing-hour | captures time-of-day operations |
| `is_peak_hour` | 1 if `19 <= hour <= 21`, else 0 | peak load effect |
| `hour_sin` | `sin(2π × hour / 24)` | cyclic hour 23 close 0/1 |
| `hour_cos` | `cos(2π × hour / 24)` | cyclic hour coordinates |
| `restaurant_frequency` | `restaurant_id.map(freq_counts).fillna(0)`, external train-only counts | popularity/experience proxy; no target leakage |
| restaurant attrs | left join `cuisine`,`rating`,`avg_prep_min`,`price_tier` | restaurant effects |
| `distance_rain_interaction` | `distance_km * 1[weather == "rain"]`; NaN distance remains NaN; missing weather rain indicator=0 | rain amplifies distance; no silent zero distance |
| `distance_bin` | `short` if distance ≤3; `medium` if 3<distance≤7; `long` if distance>7; `missing` explicit; cuts `[-inf,3,7,inf]`, `include_lowest=True`,`right=True` | robust nonlinear distance; no missing ordinary category |
| `distance_missing` | 1 if `distance_km` missing else 0 | explicit missingness; no silent assignment |
| `distance_km`,`prep_time_min`,`rider_load`,`order_value_inr`,`items`,`promo_used`,`weather`,`payment_mode`,`city`,`customer_id`,`restaurant_id`,`is_value_outlier` | retained/numeric-normalised as applicable; no silent removal; missing not filled here | later pipeline inside CV |

Raw `order_value_inr` numeric/text `INR 1,240` normalized numeric; invalid/missing -> NaN not learned stats. `weather` lowercased; `NA`/empty -> missing; `city` trimmed title + Bangalore→Bengaluru; `payment_mode` lowercased. No target-derived transformation.

## Timestamp parsing

Known explicit formats: `%Y-%m-%d %H:%M`, `%Y-%m-%d %H:%M:%S`, `%Y-%m-%dT%H:%M`, `%Y-%m-%dT%H:%M:%S`, `%d/%m/%Y %H:%M`; existing pandas datetime accepted. No `format="mixed"`/dayfirst swap; no silent `hour=0`; missing/unparsed `order_ts` raises. Part A saved `order_ts` string compatible; raw Part A day-first compatible.

## Leakage register

Every `orders.csv` column examined. **Removed from output model feature set** where present. No silent additional removals. Required `prep_time_min/rider_load` explicit. Raw `order_ts` replaced. `is_value_outlier` Part A-only not original `orders`, retained output but excluded model. `customer_id` retained output but excluded identifier.

| Column | Decision | Reason / availability at ETA display |
|---|---|---|
| `order_id` | Exclude; remove output | identifier, no predictive meaning; avoid memorisation |
| `customer_id` | Exclude model; retain output | identifier; not joined in Stage1; no silent target/identity memorisation |
| `restaurant_id` | Use safely for join + `restaurant_frequency`; retain numeric output | known restaurant; unknown freq0; restaurant ID numeric retained but later model selection documents; no order ID leakage |
| `order_ts` | Use order-time hour only; raw removed | time known; extract hour/sin/cos/peak; not target |
| `city` | Keep | customer city known at order time |
| `items` | Keep | order size known |
| `order_value_inr` | Keep | basket value known; numeric cleanup only; no target |
| `distance_km` | Keep + `distance_rain_interaction` + `distance_bin` + `distance_missing` | restaurant-customer distance known; missing explicit; later impute inside pipeline |
| `prep_time_min` | **Keep; availability decision: available** | dataset provides kitchen prep at order time; restaurant prep can be known operationally; missing later pipeline-imputed; not post-outcome. If production cannot guarantee, revise later explicitly |
| `rider_load` | **Keep; availability decision: available** | orders already assigned to rider / operations knows load at order time; generated data provides; missing later pipeline-imputed; not future cancellation/outcome. If production cannot guarantee, revise later explicitly |
| `weather` | Keep + `rain_indicator` only for interaction | current weather known; missing no silent rain; later categorical impute + OHE |
| `payment_mode` | Keep | selected before order completion; no post-outcome |
| `promo_used` | Keep | promo selection known at order time |
| `delivery_time_min` | **Exclude; remove output** | prediction target; future outcome |
| `cancelled` | **Exclude; remove output** | future outcome; cancellation target Stage2; no ETA leakage |
| `refund_issued` | **Exclude; remove output** | recorded post-outcome; leaky on purpose |
| `is_value_outlier` | **Exclude model**; retain output | Part A diagnostic from order value/training fence; not needed raw; no silent removal |
| joined `cuisine`,`rating`,`avg_prep_min`,`price_tier` | Keep | static restaurant attrs known; unmatched NaN handled safely |

**Part E compatibility:** eventual serving feature list must follow `prep_time_min` + `rider_load` keep decision and same `build_features`; no manual preprocessing; no test leakage.

## Preprocessing boundary

Milestone 1 does **not** fit imputation/scaling/OHE. No training statistic is learned. No `train_imputed/test_imputed`. No `cancelled` target used. No test set used. `distance_missing` is feature not replacement; missing numeric remains NaN; no `np.nan_to_num` silent. Milestone 2 pending reusable `ColumnTransformer`, inside CV.

## Verification results (Milestone 1)

Actual checks run; no fabricated model metrics.

- `python -m compileall -q src` — success.
- Smoke check real `data/train.csv.head(3)` + train-only `freq_counts` — success; no required leakage columns output; restaurant attrs joined; `hour/is_peak/hour_sin/hour_cos/restaurant_frequency/distance...` generated.
- `python -m pytest tests/test_features.py -q` — `.............. [100%]`; `14 passed in 3.34s`; no skipped.
- Tests: input not mutated; row count/index; restaurant join/no duplicate; unknown/missing restaurant; no row drop; hour; 18/19/21/22 peak; sin/cos; midnight; explicit timestamps; raw `INR` + day-first + `NA`; known freq; passed freq not recomputed; unknown freq0; interaction; missing distance NaN + flag + `missing`; short/medium/long cuts; missing label; leakage exclusions; `FunctionTransformer`; real Part A train; prep/rider missing; availability documented.

### Feature example (actual synthetic + real smoke)

Synthetic `2026-01-01 18:00`, restaurant1, distance5, clear: hour18, peak0, `hour_sin=-0.258819`, `hour_cos=0.965926`, known freq7 in test; `distance_bin=medium`, `distance_missing=0`, `distance_rain_interaction=0`. Real `data/train.csv.head(3)` output includes actual values; no invented model metrics. Representative real smoke rows recorded in verification output; no test-set evaluation.

### Later metrics

Pending Milestone 2+: training/validation/CV RMSE, coefficients, KNN, regularization, full-rank, RF/XGBoost, tuning, `experiment_log.csv`, final test RMSE/MAE/R², residual/segment, artifact SHA-256/size/reload. **Not fabricated.**

## Warnings / unresolved issues

- Two real checks initially failed and were fixed, not suppressed: (1) my test expected restaurant1 `South Indian` but actual `data/restaurants.csv` says `Desserts`; corrected expectation. (2) nullable `pd.NA` weather caused `ValueError cannot convert NA to integer`; added `.fillna(False)` before int. Final **14 passed**.
- One development smoke failure `AttributeError 'str' object has no attribute any` occurred while simplifying timestamp parsing; restored `day_first_mask`; final smoke + tests pass. No hidden failure.
- Git prints CRLF informational warnings (`LF will be replaced by CRLF...`) for modified Markdown in working copy; no whitespace error; no history change. No pytest warnings; `python -m compileall` success.
- No dependencies installed/changed. `xgboost` still absent for later Milestone 4, `joblib` unpinned, `pytest` unpinned; no permission to install.
- No commits/pushes. No Milestone 2 started.
- Unknown restaurant attrs remain `NaN`; later pipeline must impute inside training; no silent replacement.
- `prep_time_min/rider_load` production availability is dataset-based assumption; documented, can revise explicitly later.
- Raw uncleaned `orders.csv` not used; original `data/train.csv` used; no test evaluation.
