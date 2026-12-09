# Part B Stage 2 — Cancellation-Risk Classifier

## Objective
Predict `cancelled` (1 cancellation rare positive;0 completed) at order time. Business `FN=INR120` wasted rider dispatch; `FP=INR15` proactive confirmation. Cost `(120*FN + 15*FP)/n * 1000`, **INR per 1,000 orders**. `RMSE` not relevant. `PR-AUC`,`ROC-AUC`,`recall`,`precision`,`F1`,`accuracy`,`confusion`,`cost`. **No test-set tuning/selection/threshold choice; no test before decisions fixed; test only specified final evaluation/report.** Original Part A split; original `data/train.csv`,`data/test.csv`; no imputed Part A; test order IDs unaffected.

### Framing + leakage register
Train positive **626 / 9,568=.065426**; test positive **157 /2,392=.065635**; negative train **8,942**; test negative **2,235**. Rare positive; **dummy never-cancelled test accuracy=.9343645485** misleading; no-skill PR-AUC train=.065426; **no-skill test PR-AUC=.065635** equals test positive rate. Accuracy can be high while misses costly; ROC-AUC can look good while precision poor at low base rate; PR-AUC focuses rare positive precision-recall. `scale_pos_weight=n_negative/n_positive=8,942/626=14.277445`, training-only.

| Column/feature | Decision | Reason / order-time availability |
|---|---|---|
| order_id | exclude | identifier |
| order_ts | replace hour/peak/sincos | order-time known; raw excluded |
| customer_id | exclude | identifier; not joined Stage2 |
| restaurant_id | join + `restaurant_frequency`, not numeric raw ID | restaurant known; `freq_counts` train only; unknown0 + impute unmatched |
| city | keep | known |
| items | keep | known order size |
| order_value_inr | keep numeric; `is_value_outlier` separate Part A diagnostic excluded | known basket |
| distance_km | keep + interaction/bin + output diagnostic not model + pipeline impute; missing flag `distance_bin_missing`, no `distance_missing` redundancy | restaurant-customer known; missing impute |
| prep_time_min | **keep; available order-time** + pipeline impute | kitchen estimate/provided; not post-outcome; production operational availability flag |
| rider_load | **keep; available order-time** + pipeline impute | current dispatch load; no cancellation outcome; production availability flag |
| weather | keep + rain interaction; pipeline impute + OHE unknown | current weather known |
| payment_mode | keep | selected pre-order |
| promo_used | keep | known pre-order |
| cancelled | exclude | target `y`, not feature |
| refund_issued | exclude | recorded after outcome; leaky |
| delivery_time_min | exclude | future outcome + ETA target; leaky |
| is_value_outlier | exclude | Part A diagnostic from order value; no need |
**Leakage demonstration:** separate plain logistic with added `refund_issued`,`delivery_time_min`, test `ROC-AUC=0.9974992519129654`. Both unavailable at order time; removed; not selection; artificial post-outcome inflation doesn’t represent order-time. `freq_counts`, medians, scaling, OHE, imputation all train/CV-fold only. No test early stop.

### Features/preprocessing
Shared `build_features` first; `freq_counts` full original train. numeric `SimpleImputer(median)` + `StandardScaler`; categorical `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`. `drop="first"` logistic; full tree. `FunctionTransformer`. No `train_imputed`. No `order_value` leakage. `classes=[0,1]`.

## Five-approach model comparison
Same original train; `StratifiedKFold(n_splits=5,shuffle=True,random_state=42)`, identical folds all; pipeline re-cloned per fold; inner-train only transform + sampling; val-fold only transform/score; no val/test sampling. Positive-class weighting `scale_pos_weight`.
**SMOTE own in `src/sampling.py`, not `imblearn`, because not installed; PDF permits own.** Custom deterministic minority SMOTE applies `smote_oversample` only inside `p.fit(X_tr,y_tr)` per training fold; interpolates minority; oversample to majority count; no val/test. Sampler inside pipeline/fold structure, not scikit `Pipeline`. Original PDF `imblearn.pipeline.Pipeline` preferred if installed; condition says no install + own allowed. No SMOTE test.
**Candidates:** `LogisticRegression(max_iter=5000,random_state=42)`; `class_weight="balanced"`; SMOTE logistic; `RandomForestClassifier(n_estimators=100,class_weight="balanced",random_state=42,n_jobs=1)`; `XGBClassifier(n_estimators=200,LR.05,max_depth4,subsample.9,colsample.9,min_child_weight1,reg_alpha0,reg_lambda1,gamma0,scale_pos_weight,tree_method="hist",objective="binary:logistic",eval_metric="aucpr",random_state=42,n_jobs=1)`. No early stopping in CV. `scoring` per-metric.

| model | precision | recall | F1 | PR-AUC | ROC-AUC | PR-AUC std | selection |
|---|---:|---:|---:|---:|---:|---:|---|
| logistic_default | 0.484225 | 0.047898 | 0.086693 | **0.262072** | 0.779235 | 0.034177 | **BEST CV PR-AUC** |
| logistic_class_weight | 0.151987 | 0.682159 | 0.248508 | 0.249709 | 0.776738 | 0.029922 | not chosen |
| smote_logistic | 0.154169 | 0.686997 | 0.251756 | 0.249939 | 0.772675 | 0.030761 | not chosen |
| random_forest_class_weight | 0.000000 | 0.000000 | 0.000000 | 0.221200 | 0.748044 | 0.028561 | not chosen; no invented |
| xgboost_scale_pos_weight | 0.185091 | 0.567162 | 0.278888 | 0.253330 | 0.766382 | 0.026210 | not chosen |
Mean precision recall F1 PR-AUC ROC-AUC + `pr_auc_std`. Classification/recall `predict` + proba `predict_proba`, `pred` at.5 for CV. **Choose best mean CV PR-AUC** `logistic_default`. `gap=.00874197`; `one_fold_std=.0341768`; `gap < one fold std`, **near-tie reported honestly**; still pick stated criterion. No test performance used.

### Logistic regression .5 actual results
**Validation logistic:** confusion `[[1784,5],[120,5]]`, precision.5,recall.04,F1.074074; class predictions + probabilities first5 + actual. **Class weights validation** confusion `[[1345,444],[34,91]]`, precision.170093,recall.728,F1.275758. **Class weights test at `.5`:** confusion `[[1658,577],[43,114]]`, `TN=1658`,`FP=577`,`FN=43`,`TP=114`, precision `.164978`, recall `.726115`, F1 `.268868`; accuracy `(1658+114)/2392=.740803`; no test used selection. First-five class/probability output printed.
**Test logistic default** confusion `[[2228,7],[144,13]]`; `TN=2228,FP=7,FN=144,TP=13`; `n=2392`. `precision=13/(13+7)=.65`, `recall=13/(13+144)=.08280`, `F1=2PR/(P+R)=.14689`. Code verifies `P=TP/(TP+FP);R=TP/(TP+FN);F1=2PR/(P+R)` equals sklearn within1e-12.
**Five test orders**, actual `[0,0,0,0,1]`; **class predictions differ from predicted probabilities**. `class_at_.5 = 1 iff p >= .5`; `class_at_.13 = 1 iff p >= .13`. First five `X_test_raw`, saved final `logistic_default`.
| order | actual `cancelled` | predicted probability | class at `.5` | class at chosen `.13` |
|---:|---:|---:|---:|---:|
|1|0|0.0199363|0|0|
|2|0|0.2039514|0|1|
|3|0|0.0114330|0|0|
|4|0|0.0071715|0|0|
|5|1|0.5294137|1|1|
At `.5`, first-five classes `[0,0,0,0,1]`. No test used class weights selection.

### Interpretable tree + pruning
`DecisionTreeClassifier(criterion="gini",random_state=42)` no depth limit; `Pruned max_depth=4 min_samples_leaf=50`. **Training `X_dev`, test `X_test_raw`; test reporting only, not selection.** Same shared preprocessing fitted on `X_dev`.
Unpruned train PR **1.0**; test PR **.0897427749**; pruned train **.2008214041**; test **.1934725735**. **Train-test gap `1.0 - test → train - test`: `.9102572251→.0073488307`, change `-.9025937969`; overfitting reduced**, not chosen. Separate printed validation `X_val` values: unpruned val PR `.0769336390`, pruned val PR `.1803488401`.
Root `Gini=1-sum(class_proportion^2)=.12234297325898535`, library `.12234297325898547`, assert `<1e-9`.
**Printed pruned rules depth≤4:**
```text
|--- numeric__distance_km <= 1.50
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr > 0.02
|   |   |   |--- numeric__rider_load <= 1.78
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load > 1.78
|   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod > 0.50
|   |   |--- numeric__rider_load <= 1.78
|   |   |   |--- numeric__order_value_inr <= 0.04
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr > 0.04
|   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load > 1.78
|   |   |   |   |--- class: 0
|--- numeric__distance_km > 1.50
|   |--- numeric__rider_load <= 0.36
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- numeric__order_value_inr <= 0.07
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr > 0.07
|   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod > 0.50
|   |   |   |--- class: 0
|   |--- numeric__rider_load > 0.36
|   |   |--- numeric__order_value_inr <= -0.19
|   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr > -0.19
|   |   |   |--- numeric__rating <= 0.32
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__rating > 0.32
|   |   |   |   |--- class: 0
```
Scaled values, no causation.

## Business-cost threshold
**Training OOF** generated cloned chosen pipeline per `StratifiedKFold`, full original train, `cross_val_predict`-equivalent `_cv_oof`; no test. Sweep **0.05,0.06,...,0.95**. `FN` unflagged cancelled + `FP` flagged completed.
**Chosen `models/cancel_threshold.json` `threshold=0.13`.** `model=logistic_default`. `save threshold`. `CV best` cost per1k **5684.5736**, recall.46326,precision.23616, `FN=336`,`FP=938`,`TP=290`,`TN=8004`.
| Comparison | cost/1k | recall | precision | F1 | confusion `[[TN,FP],[FN,TP]]` |
|---|---:|---:|---:|---:|---|
| Test chosen `threshold=.13` | 5305.183946 | .509554 | .258064 | .342612 | `[[2005,230],[77,80]]` |
| Test `threshold=.5` | 7267.976588 | .082803 | .65 | .146893 | `[[2228,7],[144,13]]` |
At chosen `PR-AUC=.338818945`,`ROC-AUC=.80547457`,`accuracy=.87165552`,`FP` +`FN`. At .5 `PR-AUC=.338818945`,`ROC-AUC=.80547457`,`accuracy=.93687291`. **Cost at `.13` lower**; accuracy at `.5` higher not operational. `PR` + `cost`. Business `FP` proactive calls `INR15`, `FN` `INR120`.

## SHAP
No `shap` package installed; condition no installs. **XGBoost native `Booster.predict(pred_contribs=True)` implements TreeSHAP raw-margin contributions**, not silently substituting simple permutation. Fit verified `XGBClassifier` on original training only for this requirement; no test selection. If chosen best were not XGBoost, fit XGBoost for SHAP per original; actual chosen logistic.
**Global top5 mean |SHAP|** on test for fixed model:
| rank | feature | mean_abs_shap |
|---|---|---:|
|1|numeric__rider_load|0.4807159291961589|
|2|numeric__distance_km|0.4677356256431562|
|3|numeric__order_value_inr|0.4457862998969599|
|4|categorical__payment_mode_cod|0.40381828164775235|
|5|numeric__promo_used|0.24870302291652405|
### Three test orders; raw output margin; base + sum(shap)=raw `<1e-4` actual max2.528657e-6
**1 highest predicted risk** `test_row_position=373`. predicted prob `.8084939`, base `.05990939`, raw margin `2.5684714`, reconstructed `2.5684706`, err `8.38e-7`. Top3 `numeric__distance_km +1.2242`, `categorical__weather_heavy_rain +.6410`, `categorical__payment_mode_cod +.4093`. Sentence `distance km pushes cancel risk up; operations confirm shaky order, don't infer cause`.
**2 near median** `test_row_position=251`, proba.0361546, base.0599094, raw .11946697, reconstructed .11946684, err1.3e-7. Top3 `numeric__distance_km +1.1714`, `numeric__order_value_inr -.36164`, `categorical__payment_mode_cod -.28167`.
**3 lowest** `test_row_position=892`, proba.00004898, base.0599094, raw -2.3290865, reconstructed -2.3290871, err5.9e-7. Top3 `numeric__promo_used -.80185`, `numeric__avg_prep_min -.56214`, `numeric__items -.51331`.
Signed contributions positive increase raw cancellation margin; negative decrease. Plain operations sentences in printed output. **Not causation.** `shap.TreeExplainer` name in original; XGBoost native TreeSHAP used because `shap` not installed; additivity target raw output, **not probability**.

## Artefact
`models/cancel_pipeline.joblib` `joblib.dump(compress=3)`, full `build_features` first + `freq_counts` + preprocessing + `LogisticRegression`, no manual preprocessing. **size3569 B <25MB**; `SHA-256=3537650ba4922dc589fdf333ef7c703e394926ecbbdddeeec5ac23f2a0962bdc`. `models/cancel_threshold.json`. Reload test + no NaN + probability range + len. **Never load joblib/pickle from untrusted source.** Model version `cancel-pipeline-m5-m16-v1`.

## Verification + limitations + conclusion
Focused + full tests. All actual numbers from `scripts/partB_cancel.py`. Synthetic; no real Zomato; order-time availability `prep/rider` assumed + production check; class imbalance + near-tie; SMOTE noisy correlated; threshold costs synthetic FN/FP; val/test reliability; no causation; `pred_contribs` not `shap.TreeExplainer`; no test selection; no artifact `SHAP` separate. **Conclusion chosen logistic `.13`, MLP Stage3 does not displace; final recommendation in `partB_neural_challenger.md`.**
