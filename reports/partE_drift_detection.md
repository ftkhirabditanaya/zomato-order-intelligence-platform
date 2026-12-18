# Part E Task 5 ? Drift Detection

## Scope
- Reference dataset: `data/train.csv` (9,568 rows)
- Comparison A (original): `data/test.csv` (2,392 rows)
- Comparison B (shifted): in-memory copy of `data/test.csv` with deterministic shifts (seed 42). Original datasets were not modified.
- Script: `python scripts/partE_e5_drift.py` (repo root, deterministic).

## Methodology / formulas

### Numeric drift (6 required inputs)
Features: `items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`.

- Missing numeric values ignored when calculating numeric statistics (KS and PSI).
- PSI bins: 10 quantile bins from the **reference (train)** distribution (`np.linspace(0,1,11)` quantile edges). Duplicate quantile edges dropped; actual bin count reported per feature.
- For each bin, expected share = reference count / total non-missing reference. Actual share = comparison count / total non-missing comparison.
- Empty-bin handling: shares equal to 0 replaced with `1e-4`, then both distributions renormalized.
- PSI formula: `PSI = sum((actual_share - expected_share) * ln(actual_share / expected_share))`.
- KS test: two-sample Kolmogorov-Smirnov (`scipy.stats.ks_2samp`, two-sided). KS statistic/p-value reported separately (not used for PSI drift classification).

### Weather drift (categorical PSI)
- Categories: `clear`, `rain`, `heavy_rain`, `missing` (missing weather is its own category).
- Same PSI formula over category shares; zero shares adjusted with `1e-4` then renormalized.

### Drift classification (PSI only)
- `no drift`: PSI < 0.1
- `monitor`: 0.1 <= PSI <= 0.2
- `significant drift`: PSI > 0.2

### Model-feature classification (verified against Part B leakage register)
All 6 numeric inputs and `weather` are **model features** in the actual Part B implementation (kept as order-time available features; verified via `src/features.infer_feature_types` / Part B leakage register). None of these 6 were excluded from the model; they are still monitored as required.

## Reference/test verification (actual)
- Train rows: 9,568; missing weather: 193.
- Test rows: 2,392; missing weather: 46.
- Test weather counts (original): clear=1670, rain=492, heavy_rain=184, missing=46.

## Shifted test dataset (actual, in-memory copy only)
Applied to copy of `data/test.csv` (seed=42):
1. `distance_km` increased by exactly +4 for every row with non-missing `distance_km` (missing values left missing).
2. Randomly selected rows from every other weather category (including missing) relabelled to `heavy_rain` until heavy_rain is exactly 25% of rows (rounded to nearest whole row).

Verification:
- original heavy_rain count = 184 / 2392 (7.692%)
- target heavy_rain count = round(0.25 * 2392) = 598
- rows relabelled = 414
- final heavy_rain count = 598 / 2392 (25.000%)
- changed weather rows = 414
- non-heavy eligible before shift = 2208

## Comparison A ? train (reference) vs original test

### Numeric features
| feature | model feature? | KS statistic | KS p-value | PSI | actual bins | drift class |
|---|---|---:|---:|---:|---:|---|
| items | model_feature | 0.008048 | 0.999620 | 0.000744 | 6 | no drift |
| order_value_inr | model_feature | 0.013273 | 0.886114 | 0.001676 | 10 | no drift |
| distance_km | model_feature | 0.014177 | 0.847073 | 0.003085 | 10 | no drift |
| prep_time_min | model_feature | 0.014361 | 0.832381 | 0.002971 | 10 | no drift |
| rider_load | model_feature | 0.004769 | 1.000000 | 0.000899 | 5 | no drift |
| promo_used | model_feature | 0.008048 | 0.999620 | 0.000000 | 1 | no drift |

### Weather PSI
| feature | model feature? | PSI | drift class | reference counts (clear,rain,heavy_rain,missing) | actual counts (clear,rain,heavy_rain,missing) |
|---|---|---:|---|---|---|
| weather | model_feature | 0.000682 | no drift | 6566,2053,756,193 | 1670,492,184,46 |

## Comparison B ? train (reference) vs shifted test

### Numeric features
| feature | model feature? | KS statistic | KS p-value | PSI | actual bins | drift class |
|---|---|---:|---:|---:|---:|---|
| items | model_feature | 0.008048 | 0.999620 | 0.000744 | 6 | no drift |
| order_value_inr | model_feature | 0.013273 | 0.886114 | 0.001676 | 10 | no drift |
| distance_km | model_feature | 0.617845 | 3.40905e-321 | 4.889613 | 10 | significant drift |
| prep_time_min | model_feature | 0.014361 | 0.832381 | 0.002971 | 10 | no drift |
| rider_load | model_feature | 0.004769 | 1.000000 | 0.000899 | 5 | no drift |
| promo_used | model_feature | 0.008048 | 0.999620 | 0.000000 | 1 | no drift |

### Weather PSI
| feature | model feature? | PSI | drift class | reference counts (clear,rain,heavy_rain,missing) | actual counts (clear,rain,heavy_rain,missing) |
|---|---|---:|---|---|---|
| weather | model_feature | 0.232559 | significant drift | 6566,2053,756,193 | 1353,400,598,41 |

## Notes on bin counts / edge cases
- `promo_used` is binary (0/1); reference quantile edges collapse to a single bin after duplicate-edge removal, so PSI is 0.0 by definition.
- `items` and `rider_load` have few distinct values; duplicate quantile edges were dropped (actual bins 6 and 5).
- `distance_km` non-missing counts used for KS/PSI: reference 9180, test 2301 (missing ignored).
- `prep_time_min` non-missing: reference 9282, test 2318. `rider_load` non-missing: reference 9287, test 2314.

## Retraining rule (2 sentences)
If any monitored feature enters `monitor` (PSI 0.1?0.2), keep serving the current model but trigger a same-day investigation of data/source changes and review slice metrics before the next scheduled retraining. If any key model feature enters `significant drift` (PSI > 0.2) or monitoring drift persists across consecutive windows, freeze automated promotions, retrain/evaluate a replacement on recent validated data, and deploy only after passing the existing release gates and manual approval.
