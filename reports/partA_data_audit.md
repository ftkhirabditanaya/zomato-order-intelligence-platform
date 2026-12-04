# Part A Data Audit

## Cleaning-step log

Missing cells = total missing values across `distance_km`, `prep_time_min`, `rider_load`, and `weather`.
Raw orders are loaded with `pd.read_csv(..., keep_default_na=False, na_values=[""])`.

| cleaning_step | row_count | missing_cells |
|---|---:|---:|
| raw input (before cleaning) | 12400 | 1245 |
| 1 remove exact duplicate rows keeping first | 12000 | 1200 |
| 2 standardise strings + weather NA -> missing | 12000 | 1440 |
| 3 correct types + explicit order_ts parsing | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |

Cleaned row count: **11960**
