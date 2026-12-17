# Part C — Customer Intelligence Report

## Scope and evidence

This report documents Part C (Customer segmentation, anomaly detection and restaurant recommendation, 12 marks) using the actual repository implementation and reproducible script outputs. It covers C1–C5 only; Parts A/B remain unchanged and Part D/E are out of scope.

**Implementation sources (read-only):**
- `src/customer_intelligence.py` (C1–C5 logic)
- `scripts/partC_c1_segmentation.py`, `scripts/partC_c2_profiles.py`, `scripts/partC_c3_anomaly.py`, `scripts/partC_c4_sensitivity.py`, `scripts/partC_c5_recommendations.py`
- `tests/test_partC_c1_segmentation.py` through `tests/test_partC_c5_recommendations.py`

**Data inputs (read-only):** `data/customers.csv` (C1/C2), `data/train.csv` + `data/test.csv` + `data/anomaly_truth.csv` (C3/C4), `data/interactions.csv` + `data/restaurants.csv` (C5).

**Reproducibility note:** Values below are copied from actual script runs in this checkout (`python -m scripts.partC_c1_segmentation`, `partC_c2_profiles`, `partC_c3_anomaly`, `partC_c4_sensitivity`, `partC_c5_recommendations`). No plots, models, or datasets were created.

---

## C1: Customer segmentation (K-Means)

### Features and standardization

The segmentation uses exactly the four behavioural columns from `customers.csv` required by the PDF: `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share`. `customer_id` and `city` are excluded from clustering (and all other columns are ignored). The four features are standardized with `StandardScaler` (`fit_transform` on a copy) before K-Means, so distance is not dominated by INR-scale values.

Configuration is fixed and explicit: `KMeans(n_clusters=k, n_init=10, random_state=42)` with other KMeans parameters left at scikit-learn defaults; distance is Euclidean. A fresh model is fit for each K.

### K sweep results (K = 2 to 7)

WCSS is the within-cluster sum of squares reported as KMeans `inertia_`. The Dunn index is computed from the definition using actual pairwise Euclidean distances: `Dunn = min(inter-cluster distance) / max(intra-cluster distance)`, where inter-cluster distance is the minimum distance between points in different clusters and intra-cluster distance is the maximum distance between two points in the same cluster.

| K | WCSS | Dunn index |
|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

Full-precision script values (for auditability): K=2 WCSS 3587.042519018882103, Dunn 0.174047724420854; K=3 WCSS 900.64264657812771, Dunn 0.334182493061229; K=4 WCSS 811.790502087768459, Dunn 0.010842120421731; K=5 WCSS 741.75132605905003, Dunn 0.013769650270553; K=6 WCSS 702.14866442063385, Dunn 0.028165402125339; K=7 WCSS 667.213076687313108, Dunn 0.028165402125339.

### K selection justification (both columns)

**Selected K = 3.** The WCSS elbow is at K=3: WCSS falls sharply from 3587.04 (K=2) to 900.64 (K=3), a reduction of 2,686.40, while further increases in K give much smaller marginal reductions (90.85 from K=3→4, then 70.04, 39.60, 34.94). The Dunn index also supports K=3: it is highest at K=3 (0.334182), meaning the best separation-to-compactness tradeoff among tested K values; Dunn drops substantially for K>=4 (0.010842 to 0.028165), indicating weaker cluster separation relative to within-cluster spread. Using both columns, K=3 is the chosen segmentation.

---

## C2: Segment profiles and PCA (chosen K = 3)

### Segment profiles (original unscaled features)

C2 reuses the same C1 KMeans configuration (`n_init=10`, `random_state=42`, other defaults) on the same four standardized features, with `selected_K=3`. Profile means are reported on the original unscaled columns (not standardized), as required. Segment IDs are retained.

| Segment ID | Size | monthly_orders (mean) | avg_order_value_inr (mean) | promo_share (mean) | late_night_share (mean) | Business name | Concrete marketing/operations action |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 338 | 5.075976 | 647.267929 | 0.150118 | 0.401598 | Late-night high-value customers | Test late-night bundles for higher-value baskets; measure conversion, retention, and late-night order share before adjusting discounts. |
| 1 | 842 | 3.063040 | 280.618480 | 0.100843 | 0.054454 | Occasional low-value customers | Test a checkout value bundle with a spend threshold; measure basket value, order frequency, and retention at low promo cost. |
| 2 | 620 | 9.007887 | 421.313806 | 0.450790 | 0.097419 | Promo-heavy frequent customers | Test loyalty benefits instead of blanket discounts; measure retention per promo cost because promo share and order frequency are high. |

Total customers = 338 + 842 + 620 = 1,800 (matches `data/customers.csv`).

**Business interpretation:** Segment 0 is small but valuable at night (highest AOV and highest late-night share). Segment 1 is the largest group with low frequency/value and low promo dependence, so low-cost basket-building is safer than broad discounts. Segment 2 orders most often and uses promos heavily, making blanket discounts expensive; loyalty/perk tests should be measured against retention per promo cost.

### PCA (four standardized features)

PCA is fit with `PCA(n_components=4)` on the same four standardized features. Explained-variance ratios and cumulative variance:

| Component | Explained variance ratio | Cumulative explained variance |
|---|---:|---:|
| PC1 | 0.534105293 | 0.534105293 |
| PC2 | 0.404573496 | 0.938678789 |
| PC3 | 0.033699143 | 0.972377932 |
| PC4 | 0.027622068 | 1.000000000 |

The explained-variance ratios sum to 1.000000000 (within 1e-6). **Components needed to keep at least 95% variance: 3** (cumulative reaches 97.2377932% at PC3; PC1+PC2 give 93.8678789%).

### Two-dimensional PCA coordinates of each cluster centroid

Centroids are transformed with `pca.transform(kmeans.cluster_centers_)[:, :2]` and reported in cluster order:

| Cluster | PC1 | PC2 |
|---:|---:|---:|
| 0 | 1.433959866 | 2.230462751 |
| 1 | -1.510578061 | 0.039807225 |
| 2 | 1.269723052 | -1.270022732 |

### PCA limitation (exactly two sentences)

1. Retaining only PC1 and PC2 discards variation in PC3 and PC4, so points that appear close in two dimensions may differ in the full four-dimensional profile.
2. Principal components are linear combinations of the four standardised inputs, not intrinsically interpretable business behaviours; component signs and orientations need not map directly to customer concepts.

---

## C3: Anomaly detection (three methods)

### Data and imputation

C3 uses the cleaned orders from **training and test together** (`data/train.csv` + `data/test.csv`, concatenated in that order), giving a combined population of **11,960** orders. Ground truth is `data/anomaly_truth.csv` (`y_true = order_id.isin(anomaly_truth.order_id)`), used for evaluation only. Truth alignment is verified: 120 unique truth IDs, all 120 present in the combined population, 0 unmatched.

Missing numeric values are imputed with the **combined-population median** before anomaly detection. Required C3 numeric features and their imputation details:

| Feature | N | Missing before | Median / imputation value | Missing after |
|---|---:|---:|---:|---:|
| items | 11,960 | 0 | 4.000000 | 0 |
| order_value_inr | 11,960 | 0 | 710.000000 | 0 |
| distance_km | 11,960 | 479 | 3.550000 | 0 |
| prep_time_min | 11,960 | 360 | 18.200000 | 0 |
| rider_load | 11,960 | 359 | 2.000000 | 0 |

### Methods

**(a) Z-score rule on `order_value_inr` (|z| > 3).** `z = (x - mean) / std` using the combined imputed `order_value_inr` population standard deviation (`ddof=0`). Parameters: mean = 1,019.2277591973244, std (ddof=0) = 2,721.3713237516467, strict threshold = 3.0 (flag when `abs(z) > 3`). This catches extreme high-value baskets far from the population mean in standard-deviation units.

**(b) Interquartile-range (IQR) rule on `order_value_inr`.** Q1 and Q3 use pandas linear interpolation on combined imputed `order_value_inr`: Q1 = 405.0, Q3 = 1,064.0, IQR = 659.0. Bounds are `lower = Q1 - 1.5*IQR = -583.5`, `upper = Q3 + 1.5*IQR = 2,052.5`. Flag when `x < lower OR x > upper` (strict). Because order values cannot be negative, the lower bound is non-binding; the rule effectively flags unusually high values above 2,052.5 INR.

**(c) Isolation Forest (contamination 0.01, seed 42).** Features (in order): `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`. Model: `IsolationForest(contamination=0.01, random_state=42)` with all other parameters at scikit-learn defaults. It is fit and predicted on the combined imputed feature matrix; raw prediction `-1` is converted to anomaly (`True`) and `+1` to inlier (`False`).

### Evaluation against `anomaly_truth.csv`

Metrics are computed against truth (`anomaly_truth.csv` order IDs). TP is flagged orders that are true anomalies; FP = flagged - TP; FN = truth positives - TP. Precision/recall/F1 use zero-denominator = 0.

| Method | Flagged | TP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Z-score | 120 | 120 | 1.000000000 | 1.000000000 | 1.000000000 |
| IQR | 156 | 120 | 0.769230769 | 1.000000000 | 0.869565217 |
| Isolation Forest | 120 | 117 | 0.975000000 | 0.975000000 | 0.975000000 |

### Performance explanation

On this dataset, the Z-score rule perfectly matches the injected anomalies (all 120 flagged, all true positives). The IQR rule also recalls every true anomaly (120/120) but flags 36 additional non-truth orders (156 flagged), lowering precision to 0.769 and F1 to 0.870. Isolation Forest (contamination 0.01) flags exactly 120 rows and captures 117 true anomalies (3 missed, 3 false positives), giving balanced precision/recall/F1 of 0.975. The comparison shows a tradeoff: IQR is conservative for recall but noisy; Isolation Forest is balanced but misses a few; Z-score is exact here because the injected baskets are extreme in `order_value_inr`.

---

## C4: Isolation Forest sensitivity and limits

### Sensitivity rerun (same C3 setup)

C4 reruns only Isolation Forest on the same combined cleaned train+test population, with the same combined-population numeric median imputation, same five features in the same order (`items,order_value_inr,distance_km,prep_time_min,rider_load`), and `random_state=42` with all other IsolationForest parameters at scikit-learn defaults. Only `contamination` changes. The C3 contamination=0.01 row is reproduced exactly (C3 + C4 contamination=.01 exact match: True).

| Contamination | Flagged | TP | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005000000 | 60 | 60 | 1.000000000 | 0.500000000 | 0.666666667 |
| 0.010000000 | 120 | 117 | 0.975000000 | 0.975000000 | 0.975000000 |
| 0.020000000 | 240 | 120 | 0.500000000 | 1.000000000 | 0.666666667 |

### Effect of contamination

Contamination directly controls how many points Isolation Forest labels as anomalies. At 0.005 it flags only 60 rows: precision is perfect but recall falls to 0.50 because half the true anomalies are missed. At 0.01 it flags 120 rows and gives the best balance (F1 0.975). At 0.02 it flags 240 rows, recovering all true anomalies (recall 1.0) but doubling false positives and cutting precision to 0.50. This shows contamination is a capacity/alert-volume knob, not a quality guarantee: too low misses anomalies; too high floods operations with false alerts.

### Deployment recommendation (<=120 words)

Word count of the recommendation below: **47 words** (limit 120).

> Serve Z-score; F1=1.000, flagged=120, TP=120. IQR F1=0.870; Isolation Forest best F1=0.975. Strong skew exists: Part A order_value_inr skewness before_log=10.576142, after_log=0.667089. No masking failure is evident in observed results. Z-score can fail on strongly skewed data; masking occurs when many extreme values inflate mean/std, reducing outliers' absolute z-scores.

**Condition check (evidence):** strong skew is present (`order_value_inr` skewness before log = 10.576142, after log = 0.667089 from Part A). Masking is a real failure mode for z-score on strongly skewed/extreme-value data, but masking is **not evident** in the observed C3/C4 results (z-score still achieved F1 1.000 on this injected-anomaly setup).

---

## C5: Item-based collaborative filtering (restaurant recommendation)

### Data and sparsity

C5 uses `data/interactions.csv` (user-restaurant ratings) and validates restaurant IDs against `data/restaurants.csv` (`restaurant_id`). Interactions contain integer ratings 1–5 with no duplicates and no missing values; `interactions.user_id` is treated as the rating-panel user identifier (separate from `customers.customer_id`).

- Ratings: 19,694
- Users: 2,996
- Restaurants: 80
- Matrix cells: 239,680
- **Matrix sparsity:** `1 - n_ratings/(n_users*n_restaurants) = 0.917832109479` (91.7832% empty)

### Holdout and training-only fit

Ratings are split with `train_test_split(test_size=0.2, random_state=42, shuffle=True)` and no stratification (train 15,755; test 3,939). The item-item model is fit on the **80% training ratings only**:
- Build the user-restaurant matrix from training ratings.
- Mean-centre each user's ratings using that user's mean over that user's training ratings only (`R != 0` entries); users with no training rating use global training mean as fallback.
- Compute item-item cosine similarity between mean-centred restaurant columns (unrated entries count as 0).
- Prediction for user `u`, restaurant `i`: take restaurants rated by `u` in training with positive similarity to `i`; keep at most 10 highest-similarity neighbours (ties broken by smaller `restaurant_id`); predict `u_mean + sum(similarity * u_centred_rating) / sum(abs(similarity))`. If no positive-similarity neighbour exists, predict `u_mean`; if `u` has no training rating at all, predict global training mean.

The holdout is not used in fitting.

### RMSE comparison (test set)

| Predictor | Test RMSE |
|---|---:|
| Global-mean predictor | 1.175104761817 |
| Item-based collaborative filtering | 1.005450194171 |

**Lower predictor:** Item-based collaborative filtering. **Reason (grounded in sparsity):** item-based RMSE is lower; with observed sparsity 91.7832%, matching available shared preferences and user differences adds signal beyond the global mean. The values are in the expected reference range (global-mean about 1.175; item-based about 1.0).

### Final refit and top-5 recommendations

For final recommendations, the model is refit on **all** interactions in `interactions.csv` (recalculating user means, global mean, centred matrix, and similarities). Recommendations exclude restaurants already rated by that user anywhere in `interactions.csv` (so held-out ratings count as known/already-rated). Candidates are scored and ordered by `(-round(predicted_rating, 6), restaurant_id)`; top `k=5` are returned.

**Top-5 recommendations for user 1**

| restaurant_id | predicted_rating |
|---:|---:|
| 71 | 2.46907582068 |
| 58 | 2.3439355899 |
| 56 | 2.28860477923 |
| 46 | 2.2823923267 |
| 6 | 2.27868509623 |

**Top-5 recommendations for user 2**

| restaurant_id | predicted_rating |
|---:|---:|
| 42 | 4.78152389015 |
| 68 | 4.7236487809 |
| 10 | 4.69883124082 |
| 8 | 4.68010139365 |
| 59 | 4.64461424109 |

**Top-5 recommendations for user 3**

| restaurant_id | predicted_rating |
|---:|---:|
| 1 | 4 |
| 11 | 4 |
| 12 | 4 |
| 13 | 4 |
| 14 | 4 |

User 3 has very few ratings, so many eligible predictions tie at the user's mean (4.0); the tie-break by smaller `restaurant_id` decides the list, as expected.

---

## Limitations and audit notes

- C1–C5 scripts print outputs to stdout and do not create plots/models/datasets; this report is the required Part C Markdown deliverable.
- The C2 K choice is consistent with the C1 WCSS elbow and maximum Dunn index; C1 itself prints the table for inspection and C2 uses `selected_K=3`.
- C3/C4 anomaly evaluation uses injected ground truth from `anomaly_truth.csv` (120 IDs). This is a controlled synthetic benchmark, not proof of production anomaly performance.
- Z-score is perfect on this injected setup, but the report records the required skew/masking condition: strong skew is present in Part A `order_value_inr`; masking is not evident in observed results.
- C5 recommendations are based on sparse synthetic rating data (91.78% sparsity) and a simple item-based cosine baseline; predictions should be interpreted as offline ranking evidence, not causal preference estimates.
- No Part A/B/C/D implementation code, data, or model artifacts were changed for this report.
