# Part B Stage 1 — ETA Regression

## Complete Part B Stage 1 verification

**Scope.** All original tasks 1–8 verified on original Part A train/test split; final chosen **Lasso**; no Part C/D/E; Part A data/history unchanged. Historical milestone checks are retained as evidence, but **later completed sections supersede milestone-only scope notes**. Shared `build_features`, `split_xy`, `infer_feature_types`, `make_eta_pipeline`, `make_eta_validation_split`; seed 42; no test selection.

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

At feature-engineering boundary, no imputation/scaling/OHE statistics are fitted by `build_features`. `train_imputed/test_imputed` are not used; no `cancelled` target; no test leakage. `distance_missing` is diagnostic; `distance_bin="missing"` encodes missingness for model; no silent `np.nan_to_num`. Reusable `ColumnTransformer`, imputation + scaling + OHE fitted inside training pipeline/fold; Milestone2+ complete.

## Milestone 2 — reusable preprocessing + baseline + Linear Regression + KNN

**Scope.** No Ridge/Lasso/ElasticNet, no full-rank Milestone3, no trees/XGBoost, no tuning/log/final artifact. Original `data/train.csv`, not `train_imputed`, used; no Part A modifications. **No model test-set evaluation**; baseline test RMSE is reporting-only and never used for selection. `data/test.csv` remains untouched for model evaluation.

### Reusable preprocessing

`src/features.py` adds `split_xy`, `make_eta_validation_split`, `build_preprocessor`, `infer_feature_types`, `make_eta_pipeline`.

- `split_xy`: target `delivery_time_min` removed; required leakage + `customer_id` + `is_value_outlier` removed; raw `order_ts` retained **as input only** for `build_features`, removed output; no target stats.
- `FunctionTransformer(build_features,...` first; `ColumnTransformer` second; estimator third.
- numeric `SimpleImputer(strategy="median")` + `StandardScaler`; categorical `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`; linear `drop="first"`, tree `drop=None`; `remainder="drop"`; all fitted inside training partition/pipeline; no manual test stats; no `train_imputed/test_imputed`.
- pandas `pd.NA` normalized to `np.nan` categorical for scikit-learn; missing not silently assigned; no unknown-category error; `handle_unknown="ignore"`.
- **ETA validation split once semantics** `train_test_split(train,test_size=.2,train_size=.8,random_state=42,shuffle=True)`, no stratification; original test not used. `freq_counts` full original train only.
- **15 numeric + 5 categorical** engineered features. Numeric `items`,`order_value_inr`,`distance_km`,`prep_time_min`,`rider_load`,`promo_used`,`rating`,`avg_prep_min`,`price_tier`,`restaurant_frequency`,`hour`,`is_peak_hour`,`hour_sin`,`hour_cos`,`distance_rain_interaction`; categorical `city`,`weather`,`payment_mode`,`cuisine`,`distance_bin`. Raw `restaurant_id` remains join/freq key + output but **not continuous model feature**; `distance_missing` remains `build_features` output but **not model feature** because `distance_bin="missing"` already encodes it.

### Baseline actual results

`scripts/partB_eta_regression.py`; `PYTHONPATH=. python scripts/partB_eta_regression.py`. Training-set mean **53.91660744147157**. Baseline validation `eta_train` mean. Baseline test uses original test target only no model features; no selection. 5-fold `KFold(shuffle=True,random_state=42)` baseline computed per training fold.

| baseline | training RMSE | validation RMSE | cross-validation RMSE | test RMSE reporting-only |
|---|---:|---:|---:|---:|
| mean=53.916607 | 14.617997400995575 | 14.308816494871316 | 14.619194642241855 | 14.749624085190185 |

**30% target met at Milestone6:** chosen Lasso test RMSE reduction **66.732157% > 30%**; baseline test was reporting-only, not used to choose.

### Linear Regression actual results

5fold `KFold(n_splits=5,shuffle=True,random_state=42)`, `scoring="neg_root_mean_squared_error"`, same `cv` every approach, no test. `LinearRegression()` default, `drop="first"`. `numeric__`/`categorical__`. **RMSE in minutes.**

| model | training RMSE | validation RMSE | CV RMSE | CV std | CV folds |
|---|---:|---:|---:|---:|---:|
| LinearRegression | 4.766785972723234 | 4.776297241510386 | 4.806547548016107 | 0.13007213556509947 | 5 |

### Top 3 coefficients by absolute magnitude

| feature | coefficient | interpretation |
|---|---:|---|
| `categorical__weather_heavy_rain` | 14.151316414116527 | +14.1513 min vs baseline weather `clear`, holding others constant |
| `numeric__distance_km` | 11.178369173523716 | +11.1784 min per +1 standard deviation of training-imputed `distance_km`, holding others; numeric `StandardScaler` inside pipeline |
| `categorical__weather_rain` | 5.878121746985651 | +5.8781 min vs baseline `clear`, holding others |

One-hot coefficients are **differences vs named baseline category**, not absolute effects; baseline `clear` weather + `drop="first"`. Numeric `StandardScaler` means `numeric__*` coefficients are minutes per one standardized unit, not automatically per original physical unit; actual coefficients from fitted pipeline.

### KNN regression actual results

Scaled same pipeline. `KNeighborsRegressor(n_neighbors=k)`, k=3,5,7,9,11,13,15,17,19,21,23,25,27,29,31. 5fold CV; **best k=15 by mean CV RMSE=7.637848131702026**; CV only, no test; k15 validation RMSE=7.50710778332143; CV criterion used. RMSE minutes.

| k | training RMSE | validation RMSE | Mean CV RMSE |
|---:|---:|---:|---:|
| 3 | 5.831870559563174 | 8.259315411802355 | 8.31367418920098 |
| 5 | 6.414378034614368 | 7.856230666966251 | 7.924784121050456 |
| 7 | 6.651959542064886 | 7.634255413206481 | 7.760206207863684 |
| 9 | 6.804670098413894 | 7.572058783182975 | 7.724734282132997 |
| 11 | 6.922618276106665 | 7.52756568516809 | 7.67887034994848 |
| 13 | 7.001026474870983 | 7.554660164135064 | 7.655913612952577 |
| 15 | 7.069947456400422 | 7.50710778332143 | 7.637848131702026 |
| 17 | 7.127282033936714 | 7.507911572104202 | 7.6590489092711875 |
| 19 | 7.171912070897295 | 7.541037149654806 | 7.6800449678047045 |
| 21 | 7.223369424403333 | 7.536091768094207 | 7.701526617804672 |
| 23 | 7.269531303047825 | 7.552961746710506 | 7.714976392752677 |
| 25 | 7.318131870976595 | 7.563377529179858 | 7.749881928486081 |
| 27 | 7.359615043092907 | 7.579384677077219 | 7.777132761304467 |
| 29 | 7.4010273461622935 | 7.622780279698281 | 7.796526278330686 |
| 31 | 7.441890140377441 | 7.631458163250286 | 7.811848246136964 |

## Milestone 3 — Regularisation + full-rank verification

### Objective
Evaluate **Ridge**, **Lasso**, **ElasticNet** against ordinary Linear Regression on identical training/validation/CV data; tune only training; choose `alpha`, `l1_ratio`; investigate convergence; verify exact rank. No test-set tuning/selection/evaluation. No Milestone4+.

### Required audit + corrections
1. **Restaurant identifier:** raw `restaurant_id` was numeric inferred in Milestone2. It is an identifier, not continuous measurement. Excluded from numeric model list. Retained `restaurant_frequency`, safe restaurant join, `cuisine`,`rating`,`avg_prep_min`,`price_tier`, `restaurant_id` output. No silent removal.
2. **Missing distance redundancy:** `distance_missing` + `distance_bin="missing"` exactly encode same condition under `drop="first"`. Pre-correction actual check **34/35**, deficiency1; removing `restaurant_id` only still **33/34**; removing both restores. Model excludes `distance_missing`; `distance_bin=short/medium/long/missing` retains required missing + binning. `build_features` still emits `distance_missing`.
3. **Audit passed:** `FunctionTransformer(build_features,kw_args=...)` first; `freq_counts` full original train only; imputation/scaling/OHE inside train folds; unknown ignored; no target/leakage; ETA split unchanged; LR/KNN working untouched except `infer_feature_types` corrections. **Milestone2 + Milestone3 actual outputs rerun.**

### Ridge Regression
**What/why.** L2 penalized least squares; penalize large weights without forcing exact zeros; improve generalization; regularization controlled `alpha`.
Minimize `||y-Xw||₂² + alpha ||w||₂²`. `alpha=0` OLS; larger `alpha` shrinks; too large underfit. Ridge doesn't select zero because penalty derivative pushes smoothly toward zero but not exactly unless solver numerical underflow. Correlated predictors shrunk together. Preprocessing inside CV + `drop="first"`; `alpha` grid log spaced. Business: more stable ETA without dropping restaurant information.

### Lasso Regression
**What/why.** L1 penalty `alpha ||w||₁`; diamond shape yields sparse solutions + feature selection; `alpha=0` OLS; larger alpha shrinks/over-regularizes; correlated predictors one may be chosen at expense others. Coefficients exactly `0.0`, no rounding. Convergence `ConvergenceWarning` investigated; `max_iter=50000`, `tol=1e-5`, `selection="cyclic"`, no warning suppression; actual run **0 convergence warnings**. Preserve original physical features + required engineering; no arbitrary test selection.

### ElasticNet
**What/why.** combine L1 sparsity + L2 correlated stability. `1-l1_ratio` L2 + `l1_ratio` L1 (sklearn); `l1_ratio=.1` Ridge-like; `.9` Lasso-like; `alpha`. Tune both. Practical correlated ETA factors (weather/distance/restaurant etc.) can use mixed penalty. No test.

### Hyperparameter search spaces
| Model | Search |
|---|---|
| Linear Regression | no penalty `alpha`; fixed comparison |
| Ridge | `model__alpha` `np.logspace(-3,4,8)` = 0.001,0.01,0.1,1,10,100,1000,10000 |
| Lasso | `model__alpha` `np.logspace(-4,1,8)` actual printed values; no other hidden tuning |
| ElasticNet | `model__alpha` `np.logspace(-4,1,8)` + `model__l1_ratio=[0.1,0.25,0.5,0.75,0.9]`; 40 configurations |
Search `GridSearchCV`, `refit=True`, `error_score='raise'`, `n_jobs=1`; no early stopping; no test. `best_params_`, `best_score_`, `cv_results_`. `alpha` names `model__alpha`; `l1_ratio`. Scoring `neg_root_mean_squared_error`. Returned CV std equals RMSE fold std (sign reversal doesn't change std).

### Cross-validation methodology
Same `KFold(n_splits=5,shuffle=True,random_state=42)`, identical folds all models, original `train`. `freq_counts` complete original train; `eta_train/eta_val` `train_test_split(test_size=.2,random_state=42,no stratification)`. Select by **mean CV RMSE**; `CV RMSE Std`; train/validation RMSE; validation not selection hyperparameters. Baseline already Milestone2. No test.

### Actual model comparison
| Model | Best Parameters | Mean CV RMSE | CV RMSE Std | Training RMSE | Validation RMSE |
|---|---|---:|---:|---:|---:|
| Linear Regression | `{}` | 4.806547548016107 | 0.13007213556509947 | 4.766785972723234 | 4.776297241510386 |
| Ridge | `alpha=1.0` | 4.806428670987026 | 0.13031359110992316 | 4.766794010411456 | 4.776110285135347 |
| Lasso | `alpha=0.013894954943731374` | 4.801969065066998 | 0.12746064682889577 | 4.770281362520511 | 4.768687129124045 |
| ElasticNet | `alpha=0.013894954943731374`, `l1_ratio=0.9` | 4.803130933013184 | 0.12972975356145994 | 4.7717190263330505 | 4.769532334797546 |

### Lasso feature-selection results
Total transformed coefficients **32**. **10 exactly zero**, **22 non-zero**, actual `coef == 0.0`, no artificial rounding. Zeroed dummy/numeric means no difference from baseline/shrunk contribution after all other fields held constant; one-hot zeroed dummy no difference from baseline category. Zero features:
`numeric__items`, `numeric__restaurant_frequency`, `numeric__hour`, `categorical__city_Mumbai`, `categorical__city_Pune`, `categorical__payment_mode_cod`, `categorical__payment_mode_wallet`, `categorical__cuisine_Desserts`, `categorical__cuisine_North Indian`, `categorical__cuisine_Pizza`.

### Full-rank verification (mandatory mathematical check)
On **full original `data/train.csv`** transformed training set, `drop="first"`, numeric imputation+scaling+OHE, unknown handling irrelevant; no test. Convert sparse to dense `.toarray()`; `X`. Then `A=np.column_stack([np.ones(len(X)),X])`; `calculated_rank=np.linalg.matrix_rank(A)`; `expected=X.shape[1]+1`; `calculated_rank == expected`. Original conflict corrected minimally + regression tests.

| Matrix/feature | Actual |
|---|---:|
| number transformed features `X.shape[1]` | 32 |
| X dimensions | **9,568 × 32** |
| X + intercept dimensions `A.shape` | **9,568 × 33** |
| calculated rank | **33** |
| expected rank `X.shape[1]+1` | **33** |
| full rank | **true** |
| deficiency | **0** |
Detected source exact `distance_missing`/`distance_bin_missing`; removed `distance_missing`. `restaurant_id` removed raw identifier; no other source; no arbitrary removal. Full-rank assertion passes.

### Interpretation
**Milestone3 best CV `Lasso`, practical difference tiny; later M5 refinement selected by recorded training-only CV.** At Milestone3 Lasso mean CV **4.801969** vs Linear **4.806548**, Ridge **4.806429**, Elastic **4.803131**; difference vs LR **0.004578** minutes. Ridge doesn't improve CV; Lasso sparse but val improvement small. Regularization may reduce overfit; RMSE minutes, not MAE. Larger grids/internal Lasso grid show worse high alpha; convergence0. No test used Milestone3. Final M5 `alpha=.0187381742` CV4.80200566; FINAL test RMSE4.90688; M7 reliability + M8 artifact complete. Limitations synthetic, correlation not causation, order-time features, unknown restaurants imputed/OHE zero, correlated predictors unstable L1, no target transform, RMSE emphasizes large errors.

### Milestone3 verification
- `$env:PYTHONPATH='.'; python scripts/partB_eta_regularisation.py` success; actual outputs above.
- `python -m pytest tests/test_regularisation.py -q`: **10 passed**.
- `python -m compileall -q src scripts tests`: success.
- `python -m pytest tests/ -q`: **27 passed, 1 expected warning** in 19.50s; expected unknown-category `UserWarning`, no failures.

### Milestone2 verification

- `$env:PYTHONPATH='.'; python scripts/partB_eta_regression.py` success; actual outputs above.
- `python -m pytest tests/test_features.py tests/test_preprocessing.py -q`: **17 passed, 1 expected UserWarning** unknown categories encoded all zeros due `handle_unknown="ignore"`; no failure.
- No test model evaluation; no `GridSearchCV/RandomizedSearchCV`, no regularization, no RF/XGB, no artifact, no `experiment_log`.
- **Full-rank verification complete in Milestone3:** X `9,568×32`, intercept `9,568×33`, rank33=expected33.

## Verification results (Milestone 1)

Actual checks run; no fabricated model metrics.

- `python -m compileall -q src` — success.
- Smoke check real `data/train.csv.head(3)` + train-only `freq_counts` — success; no required leakage columns output; restaurant attrs joined; `hour/is_peak/hour_sin/hour_cos/restaurant_frequency/distance...` generated.
- `python -m pytest tests/test_features.py -q` — `.............. [100%]`; `14 passed in 3.34s`; no skipped.
- Tests: input not mutated; row count/index; restaurant join/no duplicate; unknown/missing restaurant; no row drop; hour; 18/19/21/22 peak; sin/cos; midnight; explicit timestamps; raw `INR` + day-first + `NA`; known freq; passed freq not recomputed; unknown freq0; interaction; missing distance NaN + flag + `missing`; short/medium/long cuts; missing label; leakage exclusions; `FunctionTransformer`; real Part A train; prep/rider missing; availability documented.

### Feature example (actual synthetic + real smoke)

Synthetic `2026-01-01 18:00`, restaurant1, distance5, clear: hour18, peak0, `hour_sin=-0.258819`, `hour_cos=0.965926`, known freq7 in test; `distance_bin=medium`, `distance_missing=0`, `distance_rain_interaction=0`. Real `data/train.csv.head(3)` output includes actual values; no invented model metrics. Representative real smoke rows recorded in verification output; no test-set evaluation.

### Later metrics

**Completed:** training/validation/CV RMSE, coefficients, KNN, regularization, full-rank, RF/XGBoost, exhaustive + randomized tuning, `experiments/experiment_log.csv`, FINAL test RMSE/MAE/R², residual/segment, `models/eta_pipeline.joblib` SHA-256/size/reload. See completed sections below; no unavailable metric invented.

## Milestone 4 Phase1 — Random Forest (XGBoost completed in Phase2)

### Objective
Train/evaluate **RandomForestRegressor** for `delivery_time_min`, not test; compare validation; OOB; impurity + permutation top5; reuse shared `build_features`,`split_xy`,`infer_feature_types`,`make_eta_validation_split`,`make_eta_pipeline`. No M5 tuning; no artifact; no XGBoost; no test-set evaluation.

### Algorithm + parameters
Random Forest builds `n_estimators=100` CART regression trees on **bootstrap samples**; split search at each node restricted to `max_features="sqrt"`; `max_depth=None`, `min_samples_leaf=1`; predictions averaged; variance reduction + random feature subsets decorrelate trees; OOB uses bootstrap left-out rows per tree to estimate generalization; OOB R² differs val R² due OOB sample composition/residuals + val holdout. `random_state=42`, `bootstrap=True`, `oob_score=True`, `n_jobs=1`. `n_estimators`,`max_depth`,`min_samples_leaf`,`max_features`,`learning rate`? RF has no learning rate; LR not relevant. **No hyperparameter tuning.** Numeric scaling not needed for trees but shared scaling harmless; no leakage. Tree full OHE `drop_first=False`, unknown ignored, median/most-frequent inside dev-fitted pipeline. RMSE/MAE minutes; R² explained variance; RMSE emphasizes large errors; high train R² can coexist val gap. Business reliable ETA not claimed solely from R².

### Split/leakage verified
Original `data/train.csv`, original test untouched; no `train_imputed/test_imputed`; complete original `freq_counts`. `make_eta_validation_split(train)` reused not recreated; **ETA dev7654 + val1914**. `split_xy`. Excluded `order_id`,`cancelled`,`refund_issued`,`delivery_time_min`,`customer_id`,`is_value_outlier`, raw `order_ts`; target only `y`. `restaurant_id` excluded numeric but `restaurant_frequency` + joined attrs + ID join retained. `prep_time_min`,`rider_load` kept + pipeline impute. No test read in M4 Phase1.

### Random Forest actual metrics
| Training RMSE | Validation RMSE | Training R² | Validation R² | Validation MAE | OOB R² |
|---:|---:|---:|---:|---:|---:|
| 2.1016873738035446 | 5.471917873404374 | 0.9793290484221278 | 0.8537405497199954 | 4.094243469174503 | 0.8497869389538879 |
15 numeric +5 categorical=**20 raw features**; full-OHE tree `n_transformed_features=37`. Saved linear `drop="first"` `n_transformed_features=32`. Validation predictions finite + count. Typical val MAE **4.094 min**; RMSE **5.472 min**, RMSE not average absolute. Training/val RMSE gap **3.3702**; train/val R² gap **.12559**; honest overfitting + val less accuracy. Largest val RMSE not final model choice. Historical Lasso val RMSE4.7687 lower; **M5+M6 final Lasso selection + test complete**. XGBoost verified separately in M4 Phase2 + unselected in M5.

### Impurity-based feature importance top5
Actual `feature_importances_`, `preprocessor.get_feature_names_out`, no invented names; values sum across all features **1.0**. Impurity reduction accumulated; high-cardinality/continuous can biased; correlation shares/masks; no causation.
| Feature | Importance |
|---|---:|
| `numeric__distance_km` | 0.2973646174769109 |
| `categorical__distance_bin_long` | 0.13859296692125592 |
| `categorical__distance_bin_short` | 0.09584971279719612 |
| `numeric__prep_time_min` | 0.09112823236184836 |
| `numeric__avg_prep_min` | 0.06267633336899817 |

### Permutation feature importance top5 (validation)
`scoring="neg_root_mean_squared_error"`, `n_repeats=10`, `random_state=42`; dev-fitted `build_features` + preprocessing; shuffle one transformed validation feature at time; mean increase in RMSE / decrease in negative-RMSE score; no causation. `importances_mean`,`importances_std`. Correlated features can reduce/share importance; impurity vs permutation disagreements. `weather_clear` permutation vs `avg_prep` impurity etc actual.
| Feature | Mean score decrease / RMSE increase | Std |
|---|---:|---:|
| `numeric__distance_km` | 4.534686300629779 | 0.0834629026104526 |
| `numeric__prep_time_min` | 1.7505946409194337 | 0.07576128954640239 |
| `categorical__distance_bin_long` | 1.3275852723264294 | 0.04244084144449921 |
| `categorical__distance_bin_short` | 1.0603915081120525 | 0.06830383463777358 |
| `categorical__weather_clear` | 0.9632989397871985 | 0.03380311415548943 |

### Business interpretation
Distance remains strongest; kitchen + restaurant prep + weather/distance categories matter. Better val predictions can help proactive ETA confirmations but don't prove causation; **M7 reliability complete; final M6 test + M8 artifact complete**; unknown restaurant/category safe; synthetic data + weather/city + dispatch correlation + not-causation; no silent missing; correlated features; artifact size checked.

### Verification
`$env:PYTHONPATH='.'; python scripts/partB_eta_trees.py` success; actual output. `python -m pytest tests/test_trees.py -q`: **9 passed**. `python -m compileall src scripts tests`: success. `python -m pytest tests/ -q`: **36 passed, 1 expected warning** in 13.64s; only existing unknown-category test `UserWarning`, encoded all zeros due `handle_unknown="ignore"`. `git diff --check`: checked. No hidden failure.

## Milestone 4 Phase2 — XGBoost Regression (not M4 Phase3 comparison/final)

### Objective
XGBoost **3.0.5** `XGBRegressor` regression on `delivery_time_min`, correctly transformed **`eval_set`**, **early stopping**, actual validation metrics + compare verified models; no test; no tuning; no artifact; no final selection. RF Phase1 + all M1–M3 preserved.

### Gradient boosting explained
XGBoost builds trees **sequentially**. Each new tree corrects errors/residuals left by earlier ensemble, guided by **gradient** and **Hessian** second-order info; optimize loss `reg:squarederror`; predictions accumulate across trees. `learning_rate` shrinks contribution each round; `n_estimators` cap; `max_depth` complexity; `subsample` rows + `colsample_bytree` columns randomness/regularization; `min_child_weight` leaf hessian requirement; `reg_alpha` L1 + `reg_lambda` L2 leaf regularization; `gamma` min loss reduction; `tree_method="hist"`; `random_state=42`. **Early stopping** monitors validation RMSE each round and stops after `early_stopping_rounds=25` without improvement; `best_iteration`; `best_score`. No CV/search.

### Initial M4 XGBoost parameters + justification
- `n_estimators=300`, `learning_rate=.05`, `max_depth=4`, `subsample=.9`, `colsample_bytree=.9`, `min_child_weight=1`, `reg_alpha=0`, `reg_lambda=1`, `gamma=0`, `tree_method="hist"`, `objective="reg:squarederror"`, `eval_metric="rmse"`, `random_state=42`, `n_jobs=1`, **`early_stopping_rounds=25`.**
- Reasonable conservative shallow boosting + shrinkage + mild randomization + L2, early stopping; **no M5 hyperparameter tuning.** No test-driven choices. Existing scaling harmless for XGBoost; numeric imputation+OHE inside dev-fitted pipeline; full OHE; `drop_first=False`. Same 37 features.

### Split + preprocessing verified
Original `data/train.csv`; `freq_counts` full original train; **no test**. `make_eta_validation_split(train)`, `split_xy`; dev80 **7654**, val20 **1914**; `feature_transformer`. **Preprocessing `fit_transform` on dev only**; `preprocessor.transform` val; no val fitting; val used exclusively early stop + validation; no test. Feature names + order + dimension consistent. Fit call `.fit(X_dev_transformed,y_dev,eval_set=[(X_val_transformed,y_val)],verbose=False)`. `verbose=False` doesn't disable `evals_result`. No `cross_validate/GridSearchCV/RandomizedSearchCV` `early_stopping_rounds`. No early stop inside CV. No target/leakage. `prep/rider`. No artifact.

### XGBoost actual metrics
| Training RMSE | Validation RMSE | Training R² | Validation R² | Validation MAE | Best iteration | Best score | Rounds run | Stopped early |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 4.400075518760731 | 4.900107646785329 | 0.9093965990232916 | 0.8827113365565766 | 3.578962111597649 | 184 | 4.900107645530388 | 210 | true |
- `best_score` actual validation RMSE at `best_iteration`, equals `validation_rmse_history[184]` + `min(history)`.
- `best_iteration=184` **zero-based**; best tree count **185**; `n_estimators=300`; `n_rounds_run=210`; `stopped_early=true`. Last 25 evaluated rounds no improvement; best not final added tree. `rounds_run-best_iteration-1=25`.
- Predictions `model.predict(...)` auto uses `best_iteration`; verified equal explicit **`iteration_range=(0,best_iteration+1)=(0,185)`**; if best==last no extra trees; `pred_full` not used for metrics. Finite + lengths. `iteration_range`. No claim highest R² automatically operational.
- `training_rmse`, `validation_rmse`, `training_r2`, `validation_r2`, `validation_mae`; RMSE/MAE minutes; R²; actual `validation_rmse_history` recorded; printed output generated. Best val RMSE **4.9001**; val MAE **3.5789**; val R² **.8827**; not test.

### Historical + XGBoost comparison (validation only; unavailable not invented)
| Model | Training RMSE | Validation RMSE | Validation MAE | Validation R² |
|---|---:|---:|---:|---:|
| Linear Regression | 4.766785972723234 | 4.776297241510386 | not recorded | not recorded |
| KNN (best k=15 CV; not final) | 7.069947456400422 | 7.50710778332143 | not recorded | not recorded |
| Ridge | 4.766794010411456 | 4.776110285135347 | not recorded | not recorded |
| Lasso | 4.770281362520511 | 4.768687129124045 | not recorded | not recorded |
| ElasticNet | 4.7717190263330505 | 4.769532334797546 | not recorded | not recorded |
| Random Forest | 2.1016873738035446 | 5.471917873404374 | 4.094243469174503 | 0.8537405497199954 |
| XGBoost | 4.400075518760731 | 4.900107646785329 | 3.578962111597649 | 0.8827113365565766 |
KNN historical train/val RMSE comes from k15 row; KNN validation RMSE `7.507`, but best k chosen CV **not validation**. Full Lasso CV + separate val, no test. XGBoost val RMSE lower than RF/Ridge/Elastic/LR but **Lasso val RMSE 4.7687 slightly lower**; XGBoost val MAE lower than RF; XGBoost val R² higher than RF. RF train-val RMSE gap3.3702 vs XGBoost .50003. XGBoost actual gap suggests historical Lasso slightly best val here, not final. Business lower val error + reliable ETA + segment; no test. Final selection + tuning M5 + test M6, not M4 Phase2.

### Verification
`python -m pytest tests/test_xgboost_trees.py -q`: **10 passed**. `python -m compileall -q src scripts tests`: success. `python -m pytest tests/ -q`: **46 passed, 1 expected warning** in 16.23s; sole warning existing unknown-category `handle_unknown="ignore"`, encoded all zeros. `git diff --check`: checked. No hidden failures; `verbose=False` only hides printed logs. Earlier `git diff --check` trailing spaces found + corrected; no suppression.

## Milestone 4 Phase3 — seven-model validation comparison + complete M4 documentation

### Objective + scope
Canonical **same ETA original `data/train.csv`, `make_eta_validation_split(train)` dev80/val20** validation-only comparison; actual verified outputs only; no test used in M4. Complete M4. **M5–M8 complete.**

### Metric discrepancy audit
**Original M2** committed `0e50bb9…`, `reports/partB_eta_model.md`: LR train **4.7661487556546875**, val **4.777056282849978**, CV **4.8061006421159735**, std .130026…, train/val top etc. Original pre-M3 shared features **17 numeric +5**. **Original values not overwritten/erased in Git**.
**Corrected M2 re-run at M3 + canonical M4:** LR train **4.766785972723234**, val **4.776297241510386**, CV **4.806547548016107**, std .130072…. Original verified M2 committed output + printed verification output + M3 `git show` + current scripts/report agree. **Reason:** M3 required audit removed raw numeric `restaurant_id` identifier + `distance_missing`, which duplicated `distance_bin="missing"`; shared features **15+5**, full-rank. **No changed data, no alternate test, no random seed, no metric averaging, no invented reason; feature representation correction documented.** Canonical table uses corrected shared pipeline verified in M3/M4; historical original remains committed.

### Metric distinctions
- **Validation RMSE/MAE/R² + train RMSE/R²**: held-out ETA validation after fitting dev, no test; `val MAE` + `val R²` only available where actually recorded.
- **CV RMSE/std**: separate training-only 5fold `KFold(random_state=42,shuffle=True)`; **not** validation RMSE; CV results don’t become val results.
- **OOB R²**: RF bootstrap left-out, not validation R²/OOB-RMSE; no test. **Early-stop best score**: XGBoost val RMSE at `best_iteration`, separate; val reused for early stop + reporting means not unbiased test. **KNN k=15**: chosen **CV**, reported val separate; KNN CV metric not val. **M3 Lasso best**: M3 Lasso CV best + separate val, no test. **Feature importance**: model reliance, not causation. No missing metrics estimated. `not recorded` vs `unavailable`.

### Canonical seven-model validation comparison
RMSE + MAE minutes; R² explained; train-val gap `Training RMSE - Validation RMSE`, computed only both available. Unavailable `not recorded`; no test. No `CV` values inserted into val. No model selected final.
| Model | Best parameters | Training RMSE | Validation RMSE | Validation MAE | Validation R² | Train-val RMSE gap |
|---|---|---:|---:|---:|---:|---:|
| Linear Regression | no penalty; `drop="first"`; corrected shared features | 4.766785972723234 | 4.776297241510386 | not recorded | not recorded | -0.00951126878715236 |
| KNN Regression | `k=15`; `n_neighbors=15`; k selected **CV**, corrected shared scaled pipeline | 7.069947456400422 | 7.50710778332143 | not recorded | not recorded | -0.43716032692100804 |
| Ridge Regression | `alpha=1.0`; log grid8; corrected shared pipeline | 4.766794010411456 | 4.776110285135347 | not recorded | not recorded | -0.009316274723891738 |
| Lasso Regression | `alpha=0.013894954943731374`; log grid8; `max_iter=50000`,`tol=1e-5`,cyclic | 4.770281362520511 | 4.768687129124045 | not recorded | not recorded | 0.0015942333964664712 |
| ElasticNet Regression | `alpha=0.013894954943731374`,`l1_ratio=.9`; alpha grid8×5; mixed L1/L2 | 4.7717190263330505 | 4.769532334797546 | not recorded | not recorded | 0.002186691535504437 |
| Random Forest | n100 sqrt maxDepthNone minLeaf1; full OHE; OOB; random42 | 2.1016873738035446 | 5.471917873404374 | 4.094243469174503 | 0.8537405497199954 | -3.3702304996008294 |
| XGBoost | n300 LR.05 depth4 subsample.9 col.9 child1 α0 λ1 γ0 hist; early25; `best_iteration=184`; random42 | 4.400075518760731 | 4.900107646785329 | 3.578962111597649 | 0.8827113365565766 | -0.5000321280245972 |

### Comparison conclusions
1. **Lowest recorded validation RMSE:** **Lasso** **4.768687129124045**, vs Linear4.776297241510386, ElasticNet4.769532334797546, XGBoost4.900107646785329, Ridge4.776110285135347, RF5.471917873404374, KNN7.50710778332143. Lasso val **CV RMSE4.801969065066998** also recorded separately. **No test proof.**
2. **Lowest recorded validation MAE:** **XGBoost 3.578962111597649**, next RF4.094243469174503. No invented MAE for other models. Lasso val MAE `not recorded`, so can’t claim lower/higher. XGBoost val MAE lower than RF but **not proof overall**.
3. **Largest train-validation gap:** formula `Training RMSE - Validation RMSE`. Signed value for **Random Forest = -3.3702304996008294**, **largest absolute + validation-worse gap = 3.3702304996008294**; KNN -.4372, XGBoost -.5000, LR -.0095, Ridge -.0093, Lasso +.00159, ElasticNet +.00219. `Validation - Training` opposite sign; absolute magnitudes largest **RF 3.3702**. RF overfitting signs + permutation/impurity + val gap; no arbitrary causation. XGBoost smaller val-worse gap + val; no final test. Lasso val-lower-than-train + full regularization; no underfitting claimed.
4. **Generalisation:** Validation-only **Lasso has lowest val RMSE**; XGBoost best val MAE + R² + smaller RF-style gap; RF train excellent val higher + bigger gap. KNN val + CV not enough; LR/Ridge/ElasticNet stable + slightly higher val; XGBoost better RF but not best val RMSE; Lasso val + CV historical comparison. OOB/val/CV different estimates; no test + no segment evidence. No **model appears proven underfit**; no severe underfit claim. Final `M7` + `M6`.
5. **Ensemble improvement over linear:** RF val RMSE **not** improve over recorded linear/Lasso; XGBoost val RMSE better than LR/Ridge/ElasticNet/RF but **not** Lasso; XGBoost val MAE improves RF but no Lasso MAE. XGBoost val R² improves RF + recorded LR/Ridge/ElasticNet; no XGB val R² comparison to Lasso `not recorded`. RF both importance verified; XGBoost no feature-importance requirement; no causation.
6. **Operational meaning:** e.g. Lasso val RMSE4.7687 doesn’t mean every ETA off exactly4.77; RMSE penalizes big errors + emphasizes; val MAE XGBoost3.579; XGBoost val RMSE4.900; typical off X minutes not test; reliability varies + unknown + correlated + synthetic; no final operational claim.
### Business interpretation
Validation-only M4 metrics guided candidate evaluation; **final choice was later made by M5 training-only CV, not test**. Customer-facing ETA confidence uses FINAL test + M7 city/distance reliability. Final chosen **Lasso**, test RMSE4.9069, MAE3.5301, improvement66.732%, artifact size checked. Operational monitoring + causation not claimed.

### Limitations
Synthetic; val reused across iterative milestones + XGBoost early stopping so not pristine test; historical metrics unavailable; corrected M2 original + corrected version retained; no causation; no test-based M4 selection. **M4 + M5 + M6 + M7 + M8 complete; FINAL test only at M6.**

### Verification
`python -m compileall src scripts tests`; `python -m pytest tests/ -q`; `git diff --check`; `git status --short`; `tests/test_m4_comparison.py`. Final actual output: `python -m compileall src scripts tests` success; `python -m pytest tests/ -q` **56 passed, 1 expected warning** in 19.15s; sole warning pre-existing `handle_unknown="ignore"` unknown-category test, encoded all zeros. `git diff --check`, `git status --short`. No hidden failures. Earlier Phase3 test failures were reporting arithmetic/test extraction issues, corrected; verified model outputs unchanged.

## M5 Phase1 — exhaustive Lasso GridSearchCV + experiment tracking

### Objective + scope
**M5 Phase1 historical checks.** Exhaustive `GridSearchCV` `Lasso` `model__alpha`; select hyperparameter by training-only **mean inner-CV RMSE**; evaluate `val_rmse` for **every candidate** on original ETA-val; preserve M1-M4; no test; no artifact in M5 Phase1. **M5 Phase2 XGBoost + M6–M8 complete.**

### Method + leakage controls
Original `data/train.csv`, original `make_eta_validation_split(train)`, `split_xy`, `X_dev/X_val`,`y_dev/y_val`, `freq_counts` full original train no target. ETA-dev **7654**, ETA-val **1914**. `freq_counts`. Shared `build_features` first + `ColumnTransformer` numeric `SimpleImputer(median)` + `StandardScaler`; categorical `SimpleImputer(most_frequent)` + `OneHotEncoder(drop="first",handle_unknown="ignore")`. **Each `KFold` fold cloned pipeline; fit on inner train only; transform inner val + score; no validation/test `.fit_transform`; no test `eval_set`.** No test data read. `Lasso(max_iter=50000,tol=1e-5,selection="cyclic",random_state=42)`. `scoring="neg_root_mean_squared_error"`; `cv=KFold(5,shuffle=True,random_state=42)`; `refit=True`; `n_jobs=1`; `error_score="raise"`. No other tuning.

### Search space
`LASSO_M5_ALPHAS=np.logspace(-4,1,12).tolist()`, **12 exhaustive** `alpha` values:
0.0001; 0.0002848035868435802; 0.0008111308307896872; 0.002310129700083158; 0.006579332246575682; **0.01873817422860383**; 0.05336699231206307; 0.1519911082952933; 0.4328761281083057; 1.232846739442066; 3.5111917342151275; 10.0. `PARAM_GRID={"model__alpha":LASSO_M5_ALPHAS}`.
Positive **CV RMSE mean/std** from negative-RMSE `cv_results_`, `RMSE` minutes.

### `experiments/experiment_log.csv`
Required columns `run_id,model,data_version,params_json,cv_rmse_mean,cv_rmse_std,val_rmse,test_rmse,test_mae,test_r2,notes`. **12 genuine M5 rows** `M5_LASSO_GRID_001..012`, model Lasso; `params_json={"alpha":...}`; `data_version=SHA256(data/train.csv)=6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`; at M5 `test_rmse/test_mae/test_r2=""`. Later M5-XGB + FINAL rows make total37; no `FINAL` in this M5-Phase1 stage. Final `FINAL` test-only rule verified. `val_rmse`.
### Actual candidate results
| run_id | alpha | CV RMSE mean | CV RMSE std | Validation RMSE | test metrics |
|---|---:|---:|---:|---:|---|
| M5_LASSO_GRID_001 | 0.0001 | 4.806444007458039 | 0.13005122341059872 | 4.7762150973967925 | empty |
| M5_LASSO_GRID_002 | 0.0002848035868435802 | 4.806255979746369 | 0.13001221424152937 | 4.776010565046336 | empty |
| M5_LASSO_GRID_003 | 0.0008111308307896872 | 4.805719766957955 | 0.12994615503469473 | 4.775586839397255 | empty |
| M5_LASSO_GRID_004 | 0.002310129700083158 | 4.80458317218177 | 0.12966304511623777 | 4.774580081839795 | empty |
| M5_LASSO_GRID_005 | 0.006579332246575682 | 4.802761725089762 | 0.12894334210392747 | 4.772258692911957 | empty |
| M5_LASSO_GRID_006 | 0.01873817422860383 | **4.802005663795324** | 0.12714431342218702 | **4.767394160403315** | empty |
| M5_LASSO_GRID_007 | 0.05336699231206307 | 4.813366145554101 | 0.12791237806969014 | 4.7737731377215615 | empty |
| M5_LASSO_GRID_008 | 0.1519911082952933 | 4.876931047218889 | 0.1410981955407063 | 4.839197174862626 | empty |
| M5_LASSO_GRID_009 | 0.4328761281083057 | 5.363546172921543 | 0.15461304892206795 | 5.323934039157819 | empty |
| M5_LASSO_GRID_010 | 1.232846739442066 | 6.717772040702636 | 0.1661799216356518 | 6.7839525637665705 | empty |
| M5_LASSO_GRID_011 | 3.5111917342151275 | 8.812528449897334 | 0.17054453492777852 | 8.874633588470932 | empty |
| M5_LASSO_GRID_012 | 10.0 | 13.501908410370891 | 0.20389137323635184 | 13.26882202101524 | empty |
**CV-ranked output display isn't reselection.** Selected `best_params={'alpha':0.01873817422860383}` `best_index=5`, `best_cv_rmse_mean=4.802005663795324`, `best_cv_rmse_std=.1271443134`, `best_val_rmse_reporting_only=4.7673941604`. No test.
### Interpretation
Small alpha leaves Lasso near corrected M3 + previous val; selected alpha `.018738`. Original M3 `alpha=.013895`, CV `4.8019690651`, val `4.7686871291`. M5 `alpha=.018738`, CV `4.8020056638` (slightly above original CV), val `4.7673941604` (slightly lower original val), but **no test inference**. Small practical differences; no test; no causation. Simplicity Lasso perhaps still warranted in M6. Higher alpha hurts; no convergence warning. Lasso coefficient sparsity for tuned model not recomputed in M5 + not required; no test.

### Verification
`python -m compileall src scripts tests`; `python -m pytest tests/test_m5_lasso_grid.py -q`; **all M5 Phase1 checks**; `python -m pytest tests/ -q`. Focused checks test no leakage/no test; split reuse; CV config; 12 grid; fold-specific; per-candidate; best CV-only; schema; val empties; no FINAL; data hash; reproducibility conditions; append.
Final full output: `python -m pytest tests/ -q` **64 passed, 1 expected warning** in 276.62s; `python -m compileall src scripts tests` success; `git diff --check` no whitespace error (CRLF notices only). Sole warning pre-existing `handle_unknown="ignore"` unknown-category test encoded all zeros. M5 `CONVERGENCE WARNINGS 0`; `OTHER WARNINGS forwarded 0`. No hidden failure.

## M5 Phase2 — XGBoost RandomizedSearchCV
24 actual sampled configurations `n_iter=24`, `random_state=42`, shared `KFold5 shuffle`, negative RMSE; no test. Fixed `n_estimators=300`, `objective`,`eval_metric`,`tree_method`,`n_jobs`, `random_state`. **No `early_stopping_rounds` / no `eval_set` inside `RandomizedSearchCV`.**
Ranges `learning_rate loguniform[.01,.3]`, `max_depth randint[2,7]`, `subsample uniform[.6,1]`, `colsample_bytree uniform[.6,1]`, `min_child_weight loguniform[.5,10]`, `reg_alpha loguniform[1e-4,10]`, `reg_lambda loguniform[.1,10]`, `gamma uniform[0,1]`.
Best sampled `M5_XGB_RANDOM_007`, `CV RMSE=4.929135858969397`, `CV std=.11647761439986365`, val reporting `4.907854538925994`. Best params `colsample_bytree=.8650089`,`gamma=.3117111`,`learning_rate=.0586413`,`max_depth=3`,`min_child_weight=2.73883`,`reg_alpha=.0001434`,`reg_lambda=4.83693`,`subsample=.7799`. Other verified Lasso M5 `CV=4.80200566`, so **XGBoost not selected by mean CV.** All24 logs retained.
Separate verified XGBoost M4 early-stopping evidence retained, not confused with M5 `RandomizedSearchCV`.

## M6 Final selection + untouched test evaluation + FINAL
Chosen **Lasso `alpha=0.01873817422860383`**, source `M5_LASSO_GRID_006`, by minimum recorded train-only `cv_rmse_mean`, no test. No extra tune/feature selection. `CV RMSE=4.802005663795324`,`CV std=.1271443134`,`FINAL val_rmse=4.767394160403315`,`FINAL val source same ETA-dev + X_val separate val; not FINAL selection`.
Refit `Lasso(max_iter50000,tol1e-5,selection="cyclic",random_state42,alpha=.018738...)`, shared pipeline `drop="first"`, full original `data/train.csv`, `freq_counts`, complete train.
**FINAL test once:** `test_rmse=4.9068817819656445`, `test_mae=3.5301194258912525`, `test_r2=0.8893164715522854`, test N2392. Baseline `training-set mean` `baseline_test_rmse=14.749624085190185`, `baseline_train_mean=53.91660744`, `improvement=66.73215701210616%`; **30% reduction target met**. RMSE minutes; not test used earlier.
**Success metric** `delivery_time_min`, regression, RMSE; test `MAE`,`R²`. **FINAL row only test metrics**; test fields empty all other36; total37.
`FINAL` `params_json={"alpha":0.018738...}` `data_version=SHA256(data/train)=6562cc...`.
### Business interpretation
Typical absolute error val/test not identical; test **RMSE4.907**; RMSE penalizes large errors + not typical absolute; test MAE **3.530** means average absolute error3.53 min, test RMSE4.907; **customer ETA can claim trustworthy with segment caveats only**; final operational reliability requires monitoring.

## M7 Residual + segment analysis
`residual=actual-predicted`. test residual mean **-0.0436479590433855**, residual std **4.90771361539721**; test RMSE4.90688 + MAE3.53012 + R².88932; not residual std confusion.
### City-wise test RMSE
| city | order_count | RMSE |
|---|---:|---:|
| Bengaluru | 518 | 4.669963760110259 |
| Delhi | 450 | 4.66356619864151 |
| Hyderabad | 426 | 4.9182455454346306 |
| Mumbai | 525 | 4.803953276450408 |
| Pune | 473 | 5.457703982963932 |
**Least reliable city Pune**; others ranked; no test selection now.
### Distance-band test RMSE
**Cutpoints:** short `distance_km <=3`, medium `3 < distance <=7`, long `distance_km >7`, `right=True`, `include_lowest`; missing separate `distance_missing`; no missing distance assigned ordinary; missing distance not imputed for segment evaluation; distance output still pipeline-imputed for model.
| distance_band | order_count | RMSE | residual_std |
|---|---:|---:|---:|
| short | 950 | 3.588124371948225 | 3.5897651714632706 |
| medium | 1021 | 4.186757079862858 | 4.1870880977078135 |
| long | 330 | 5.571151301217413 | 5.572906752222203 |
| distance missing | 91 | 13.757298263318509 | 13.829044378113672 |
**Short<medium<long widening in short/medium/long.** `distance missing` separate; **least reliable segment `distance missing` RMSE13.757** + Pune city; `distance missing` no band.
**Business communication:** typical estimate off X minutes not literal; bigger intervals/disclosure for long + distance missing + Pune; actual `distance missing` high error; no causal claim.
**Limitations:** synthetic data + simple imputation + correlated features + weather/restaurant/city unseen + no real-world drift; `distance missing` + long + Pune; no test hyperparam; no causation.

## M8 Final artefact
`models/eta_pipeline.joblib`, `joblib.dump(...,compress=3)`, raw-row `build_features` first + embedded freq + preprocessing + final estimator.
**Size** `3445` bytes `<25MB`. **SHA-256 `2032e69362fc17977aa7b701ae4372c295403191252cced4ef46ffee623de2b2`.**
Reload `joblib.load` trusted local; `predict` five test + five complete rows + first five; match atol1e-12; output lengths; finite; maxdiff0; unseen restaurant id999999 safe. No NaN/inf. **Never load joblib/pickle from untrusted source.**
M8 output + tests.

## Warnings / unresolved issues

- Two real checks initially failed and were fixed, not suppressed: (1) my test expected restaurant1 `South Indian` but actual `data/restaurants.csv` says `Desserts`; corrected expectation. (2) nullable `pd.NA` weather caused `ValueError cannot convert NA to integer`; added `.fillna(False)` before int. Final **14 passed**.
- One development smoke failure `AttributeError 'str' object has no attribute any` occurred while simplifying timestamp parsing; restored `day_first_mask`; final smoke + tests pass. No hidden failure.
- Git prints CRLF informational warnings (`LF will be replaced by CRLF...`) for modified Markdown in working copy; no whitespace error; no history change. No pytest warnings; `python -m compileall` success.
- No dependencies installed/changed. `xgboost` still absent for later Milestone 4, `joblib` unpinned, `pytest` unpinned; no permission to install.
- No commits/pushes. No Milestone 2 started.
- Unknown restaurant attrs remain `NaN`; later pipeline must impute inside training; no silent replacement.
- `prep_time_min/rider_load` production availability is dataset-based assumption; documented, can revise explicitly later.
- Raw uncleaned `orders.csv` not used; original `data/train.csv` used; no test evaluation.
