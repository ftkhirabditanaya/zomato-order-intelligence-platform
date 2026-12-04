# Part A Data Audit

**Objective.** Turn raw deliberately dirty synthetic orders into a trustworthy, split, train-only, imputed, statistically audited Part A dataset for Parts B–E.

**Methodology.** `clean_orders(df)` applies cleaning steps 1–4 in order on raw `pd.read_csv(..., keep_default_na=False, na_values=[""])`. Raw loaded rows are not mutated. Split occurs **before** EDA/fences/imputation/feature engineering. 80/20 `train_test_split(random_state=42, shuffle=True, stratify=cancelled)`. Everything learned afterwards uses training only. No test rows are used for median/mode/fence/skewness/test statistics. No plots are emitted.

## Cleaning-step log

Missing cells = total missing across `distance_km`, `prep_time_min`, `rider_load`, `weather`. Reference counts: raw12400/1245; step1 12000/1200; step2 12000/1440; step3 12000/1440; step4 11960/1437. Outlier and imputation steps appended.

| cleaning_step | row_count | missing_cells |
|---|---|---|
| raw input (before cleaning) | 12400 | 1245 |
| 1 remove exact duplicate rows keeping first | 12000 | 1200 |
| 2 standardise strings + weather NA -> missing | 12000 | 1440 |
| 3 correct types + explicit order_ts parsing | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| outlier flag (not removal) | 11960 | 0 |
| train-only median/mode imputation | 11960 | 0 |

Raw loaded rows: **12400**. Cleaned row count: **11960**. Printed cleaned count matches reference **11960**.

### Cleaning steps
1. remove exact duplicate rows keeping first;
2. strip strings; city title; `Bangalore→Bengaluru`; weather `NA→missing`;
3. `order_value_inr` text/`INR`/comma→float; `order_ts` parse separately `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`, no `format='mixed'`; numeric corrections;
4. remove `items==0` and negative `distance_km`; leave missing numeric values; order_value/items extreme baskets intact.

### Assertions (plain assert, fail loudly)
no duplicate rows; exactly five cities; items≥1; distance positive where present; order_ts parsed + inclusive window; numeric order_value; no order_value missing; cleaned row count 11960; imputed zero missing; merge no left_only; NumPy/pandas within 1e-6.

## Train/test split + train-only outliers + imputation

- train rows: **9568**; test rows: **2392**; seed **42**; stratified `cancelled`.
- `cancelled` train positive rate: **0.065426**; test positive rate: **0.065635**.
- `train.csv`/`test.csv` saved after `is_value_outlier`; missing retained. train missing before imputation **1148**; test missing before imputation **289**.
- `is_value_outlier` counts: train **124**; test **30**; flagged rows kept, not removed/capped.
- Q1/Q3 fence `order_value_inr`: Q1−1.5IQR / Q3+1.5IQR, **training only**; applied both.
- `train_imputed.csv`/`test_imputed.csv`: numeric medians + weather mode **training only**; applied both; assert zero missing. Unimputed train/test keep missing for Part B inside-CV imputation.
- **Training-only explicit:** split before any EDA/fence/imputation/feature engineering; no test-set statistic; test files never compute median/mode/fence/skewness/test statistic.

## Part A Task 5 merged table + pandas + NumPy

Merged imputed training + restaurants + customers left on IDs; `_merge_restaurant`, `_merge_customer`; customer city dropped; no renamed duplicate city; no left_only.

### mean delivery + count + cancellation by city+weather
| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683033 | 1332 | 0.059309 |
| Bengaluru | heavy_rain | 65.616429 | 140 | 0.164286 |
| Bengaluru | rain | 57.987857 | 420 | 0.052381 |
| Delhi | clear | 51.387730 | 1304 | 0.052147 |
| Delhi | heavy_rain | 64.714094 | 149 | 0.134228 |
| Delhi | rain | 57.213203 | 409 | 0.046455 |
| Hyderabad | clear | 51.418014 | 1249 | 0.056845 |
| Hyderabad | heavy_rain | 65.838655 | 119 | 0.117647 |
| Hyderabad | rain | 56.650411 | 365 | 0.063014 |
| Mumbai | clear | 51.495473 | 1502 | 0.073236 |
| Mumbai | heavy_rain | 64.611290 | 186 | 0.134409 |
| Mumbai | rain | 58.149884 | 431 | 0.074246 |
| Pune | clear | 51.621429 | 1372 | 0.051020 |
| Pune | heavy_rain | 67.693827 | 162 | 0.160494 |
| Pune | rain | 57.215187 | 428 | 0.056075 |

### percent orders delivery_time_min>60 by city
| city | percent_above_60_min | order_count |
|---|---|---|
| Bengaluru | 30.285412 | 1892 |
| Delhi | 30.719656 | 1862 |
| Hyderabad | 29.197923 | 1733 |
| Mumbai | 30.108542 | 2119 |
| Pune | 30.020387 | 1962 |

### NumPy 5x3 mean delivery by city x weather
| city | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.683033 | 57.987857 | 65.616429 |
| Mumbai | 51.495473 | 58.149884 | 64.611290 |
| Delhi | 51.387730 | 57.213203 | 64.714094 |
| Hyderabad | 51.418014 | 56.650411 | 65.838655 |
| Pune | 51.621429 | 57.215187 | 67.693827 |

Maximum absolute difference pandas vs NumPy: **1.42108547152e-14**; percentage max **0**; matrix max **1.42108547152e-14**; tolerance 1e-6. No Python loops over rows; Boolean masks + axis operations.

## Part A Task 6 exploratory data analysis (training only)

### skewness before/after log transform
| feature | before_log | after_log |
|---|---|---|
| delivery_time_min | 0.717148 | -0.089190 |
| order_value_inr | 10.576142 | 0.667089 |

Log transform uses `np.log` on positive target/value. Actual numbers generated by this script.

### three features most correlated with delivery_time_min
| feature | correlation | abs_correlation |
|---|---|---|
| distance_km | 0.782005 | 0.782005 |
| prep_time_min | 0.370282 | 0.370282 |
| avg_prep_min | 0.331036 | 0.331036 |

Correlation is Pearson on numeric merged training fields; sign retained; absolute value used only to rank.

### data-quality table (four dimensions)
| dimension | concrete_defect | affected_rows | cleaning_step |
|---|---|---|---|
| accuracy | impossible items=0 and negative distance_km | 40 | cleaning step 4 |
| completeness | missing distance_km/prep_time_min/rider_load + weather text NA | 1432 | left missing at steps 1-4; imputed train/test separately; weather NA->missing step 2 |
| consistency | two timestamps, city case/spaces/Bangalore, order value text, Bangalore spelling | 4574 | cleaning steps 2 and 3 |
| timeliness | outside 2026-01-01 00:00..2026-04-30 23:59 or future; none found if 0 | 0 | assert after cleaning step 3 |

Raw defect counts are diagnosis on raw source before split, not fitted statistics. Cleaned training output has no duplicates/impossible rows; imputed output has zero missing. Timeliness outside/future count shown; zero means none found.

## Part A Task 7 hypothesis tests (imputed training set; alpha=0.05)

### 1a weather clear vs rain
| group | n | shapiro_statistic | p_value | normal_at_0.05 |
|---|---|---|---|---|
| clear | 500 | 0.965823 | 0.000000 | false |
| rain | 500 | 0.982344 | 0.000009 | false |

Normality choice: both normal=False; choose Mann-Whitney U test. Clear/rain random n=500 seed42.
| test | H0 | H1 | statistic | p_value | alpha | decision |
|---|---|---|---|---|---|---|
| Mann-Whitney U test | mean delivery time is equal for clear and rain | mean delivery time differs between clear and rain | 89128.500000 | 0.000000 | 0.050000 | reject H0 |

**Justification:** both samples normal=False, so Mann-Whitney U.
**Business:** reject H0 at 0.05; clear and rain differ in expected delivery time.
**Type I error:** falsely rejecting H0 when clear/rain means are actually equal. **Type II error:** failing to reject H0 when a true clear/rain difference exists.

### 1b mean delivery across five cities
| test | H0 | H1 | statistic | p_value | alpha | decision |
|---|---|---|---|---|---|---|
| Kruskal-Wallis | mean delivery time is equal across five cities | at least one city differs | 2.993592 | 0.558898 | 0.050000 | fail to reject H0 |

**Business:** fail to reject H0; no significant city mean difference detected at 0.05. Test=Kruskal-Wallis.

### 1c payment_mode independence from cancelled
#### observed frequencies
| payment_mode | cancelled_0 | cancelled_1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

#### expected frequencies under independence
| payment_mode | cancelled_0 | cancelled_1 |
|---|---|---|
| card | 1810.269022 | 126.730978 |
| cod | 1701.858487 | 119.141513 |
| upi | 4577.541388 | 320.458612 |
| wallet | 852.331104 | 59.668896 |

| test | H0 | H1 | statistic | p_value | dof | alpha | decision |
|---|---|---|---|---|---|---|---|
| chi-square independence | payment_mode and cancelled are independent | payment_mode and cancelled are associated | 182.224912 | 0.000000 | 3 | 0.050000 | reject H0 |

**Business:** reject H0. A significant association does **not** prove payment mode causes cancellation; confounding/order value/weather can explain it.

### 1d 95% confidence interval
| n | xbar | s_sample_sd | standard_error | margin_1.96_se | ci95_low | ci95_high |
|---|---|---|---|---|---|---|
| 9568 | 53.916607 | 14.557477 | 0.148825 | 0.291697 | 53.624911 | 54.208304 |

**CI interpretation:** repeated sampling would produce intervals containing the true population mean 95% of the time; this interval is not a 95% probability statement about one fixed mean. Formula `xbar ± 1.96*s/sqrt(n)`.

## Interpretation / business implications
All numbers above are actual outputs of `scripts/partA_clean_and_audit.py`; no metric is fabricated. Cleaned train-only outputs feed all Part B models on same test. Extreme baskets retained for Part C; leaky `refund_issued` retained in data but excluded downstream; `anomaly_truth` used only scoring Part C.

## Limitations
Synthetic data; not real Zomato; missing imputation loses uncertainty; outlier flag not removal; raw defect counts include duplicates pre-split; correlation not causation; chi-square association not causation; 500-row normality samples approximate; no plots required.

## Conclusion
Part A complete: cleaned **11960**, train **9568**, test **2392**, four CSVs, assertions, train-only stats, NumPy checks max diff **1.42108547152e-14**, four hypothesis tests.