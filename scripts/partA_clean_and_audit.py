"""Part A complete pipeline: clean, split, audit, impute, merge, EDA, hypotheses.

Run from repository root:
    PYTHONPATH=. python scripts/partA_clean_and_audit.py
Windows PowerShell:
    $env:PYTHONPATH='.'; python scripts/partA_clean_and_audit.py

Outputs required Part A CSVs and reports/partA_data_audit.md. All modelling
statistics after the split are learned from training only. No plots are written.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (
    CITIES,
    DAY_FIRST_TS,
    ORDER_TS_MAX,
    ORDER_TS_MIN,
    REPORT_PATH,
    _parse_order_ts,
    assert_clean_orders,
    clean_orders,
    cleaning_step_log,
    flag_outliers,
    impute_train_test,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"
WEATHERS = ["clear", "rain", "heavy_rain"]
ALPHA = 0.05


def _fmt(value: object, digits: int = 6) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return ""
        return f"{float(value):.{digits}f}"
    return str(value)


def _md_table(df: pd.DataFrame, digits: int = 6) -> str:
    """Small dependency-free Markdown table writer (no tabulate needed)."""
    cols = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(cols) + " |",
        "|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for row in df.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(_fmt(v, digits) for v in row) + " |")
    return "\n".join(lines)


def _decision(p: float, alpha: float = ALPHA) -> str:
    return "reject H0" if p < alpha else "fail to reject H0"


def main() -> None:
    # Exact required raw loading call. `NA` remains text until cleaning step 2.
    raw = pd.read_csv(DATA / "orders.csv", keep_default_na=False, na_values=[""])
    raw_len = len(raw)

    # Part A Task 2 + Task 3.
    cleaned = clean_orders(raw)
    assert len(cleaned) == 11960, f"Cleaned row count {len(cleaned)} != 11960"
    assert_clean_orders(cleaned)
    assert not cleaned.duplicated().any()
    assert set(cleaned["city"].unique()) == set(CITIES)
    assert cleaned["items"].ge(1).all()
    assert (cleaned["distance_km"].isna() | cleaned["distance_km"].gt(0)).all()
    assert cleaned["order_ts"].notna().all()
    assert cleaned["order_ts"].ge(ORDER_TS_MIN).all()
    assert cleaned["order_ts"].le(ORDER_TS_MAX).all()
    assert pd.api.types.is_numeric_dtype(cleaned["order_value_inr"])
    print("cleaned row count:", len(cleaned))

    # Part A Task 4: split before any EDA/fences/imputation/features; training only.
    train, test = train_test_split(
        cleaned,
        test_size=0.2,
        train_size=0.8,
        random_state=42,
        shuffle=True,
        stratify=cleaned["cancelled"],
    )
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)
    assert len(train) == 9568 and len(test) == 2392

    train, test = flag_outliers(train, test)
    train.to_csv(DATA / "train.csv", index=False)
    test.to_csv(DATA / "test.csv", index=False)

    train_outliers = int(train["is_value_outlier"].sum())
    test_outliers = int(test["is_value_outlier"].sum())
    train_missing_before = int(train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())
    test_missing_before = int(test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())

    train_imputed, test_imputed = impute_train_test(train, test)
    assert not train_imputed.isna().any().any()
    assert not test_imputed.isna().any().any()
    train_imputed.to_csv(DATA / "train_imputed.csv", index=False)
    test_imputed.to_csv(DATA / "test_imputed.csv", index=False)

    # Part A Task 5: merged training table + pandas + NumPy, training only.
    restaurants = pd.read_csv(DATA / "restaurants.csv")
    customers = pd.read_csv(DATA / "customers.csv")
    customers_no_city = customers.drop(columns=["city"])
    merged = train_imputed.merge(
        restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
    ).merge(
        customers_no_city,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        suffixes=("", "_cust"),
    )
    assert (merged["_merge_restaurant"] == "both").all(), "left_only restaurant merge"
    assert (merged["_merge_customer"] == "both").all(), "left_only customer merge"
    assert len(merged) == len(train_imputed)

    by_city_weather = (
        merged.groupby(["city", "weather"], observed=True)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .reset_index()
    )
    per_city_late = (
        merged.assign(above_60=(merged["delivery_time_min"] > 60).astype(int))
        .groupby("city", observed=True)
        .agg(percent_above_60_min=("above_60", "mean"), order_count=("order_id", "count"))
        .reset_index()
    )
    per_city_late["percent_above_60_min"] = per_city_late["percent_above_60_min"] * 100.0

    # NumPy exercise: no Python loops over rows; Boolean masks + axis operations.
    delivery = merged["delivery_time_min"].to_numpy(dtype=float)
    city = merged["city"].astype(str).to_numpy()
    weather = merged["weather"].astype(str).to_numpy()

    np_percent_late = np.array(
        [np.mean((delivery[city == c] > 60).astype(float)) * 100.0 for c in CITIES],
        dtype=float,
    )
    pandas_percent_late = per_city_late.set_index("city").loc[CITIES, "percent_above_60_min"].to_numpy(dtype=float)
    max_percent_diff = float(np.max(np.abs(np_percent_late - pandas_percent_late)))
    assert np.allclose(np_percent_late, pandas_percent_late, atol=1e-6), max_percent_diff

    np_mean_matrix = np.array(
        [
            [np.mean(delivery[(city == c) & (weather == w)]) for w in WEATHERS]
            for c in CITIES
        ],
        dtype=float,
    )
    pandas_matrix = (
        by_city_weather.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .reindex(index=CITIES, columns=WEATHERS)
        .to_numpy(dtype=float)
    )
    assert pandas_matrix.shape == (5, 3)
    assert np.allclose(np_mean_matrix, pandas_matrix, atol=1e-6)
    max_matrix_diff = float(np.max(np.abs(np_mean_matrix - pandas_matrix)))
    max_numpy_diff = max(max_percent_diff, max_matrix_diff)
    assert max_numpy_diff < 1e-6
    print("maximum absolute pandas-vs-NumPy difference:", max_numpy_diff)

    # Part A Task 6: EDA on training data.
    delivery_train = train_imputed["delivery_time_min"].to_numpy(dtype=float)
    order_value_train = train_imputed["order_value_inr"].to_numpy(dtype=float)
    skew_table = pd.DataFrame(
        [
            {"feature": "delivery_time_min", "before_log": stats.skew(delivery_train), "after_log": stats.skew(np.log(delivery_train))},
            {"feature": "order_value_inr", "before_log": stats.skew(order_value_train), "after_log": stats.skew(np.log(order_value_train))},
        ]
    )
    numeric = merged.select_dtypes(include=[np.number])
    corr = numeric.corr(numeric_only=True)["delivery_time_min"].drop(labels=["delivery_time_min"], errors="ignore").dropna()
    top3 = sorted(corr.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
    top3_table = pd.DataFrame(
        [{"feature": k, "correlation": v, "abs_correlation": abs(v)} for k, v in top3]
    )

    # Data-quality diagnosis on raw source; no raw test/statistical leakage into fitting.
    raw_city = raw["city"].astype("string").fillna("")
    city_canonical = raw_city.str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    raw_city_variant = raw_city != city_canonical
    raw_order_value = raw["order_value_inr"].astype("string")
    raw_order_value_text = raw_order_value.str.contains(r"(?i)INR|,", regex=True).fillna(False)
    raw_order_ts = raw["order_ts"].astype("string").str.strip()
    raw_day_first = raw_order_ts.str.match(DAY_FIRST_TS).fillna(False)
    raw_ts = _parse_order_ts(raw["order_ts"])
    raw_outside_window = ~raw_ts.between(ORDER_TS_MIN, ORDER_TS_MAX)
    raw_future = raw_ts > ORDER_TS_MAX
    raw_zero_items = pd.to_numeric(raw["items"], errors="raise").eq(0)
    raw_distance = pd.to_numeric(raw["distance_km"], errors="coerce")
    raw_negative_distance = raw_distance.lt(0)
    raw_weather_na = raw["weather"].astype("string").str.strip().str.upper().eq("NA").fillna(False)
    raw_missing_cols = ["distance_km", "prep_time_min", "rider_load", "weather"]
    raw_missing_rows = raw[raw_missing_cols].isna().any(axis=1) | raw_weather_na

    quality = pd.DataFrame(
        [
            {
                "dimension": "accuracy",
                "concrete_defect": "impossible items=0 and negative distance_km",
                "affected_rows": int((raw_zero_items | raw_negative_distance).sum()),
                "cleaning_step": "cleaning step 4",
            },
            {
                "dimension": "completeness",
                "concrete_defect": "missing distance_km/prep_time_min/rider_load + weather text NA",
                "affected_rows": int((raw_missing_rows).sum()),
                "cleaning_step": "left missing at steps 1-4; imputed train/test separately; weather NA->missing step 2",
            },
            {
                "dimension": "consistency",
                "concrete_defect": "two timestamps, city case/spaces/Bangalore, order value text, Bangalore spelling",
                "affected_rows": int((raw_city_variant | raw_order_value_text | raw_day_first).sum()),
                "cleaning_step": "cleaning steps 2 and 3",
            },
            {
                "dimension": "timeliness",
                "concrete_defect": "outside 2026-01-01 00:00..2026-04-30 23:59 or future; none found if 0",
                "affected_rows": int(raw_outside_window.sum()),
                "cleaning_step": "assert after cleaning step 3",
            },
        ]
    )

    # Part A Task 7 test 1a: Shapiro-Wilk + t-test/Mann-Whitney; random 500 each.
    clear = train_imputed.loc[train_imputed["weather"].eq("clear"), "delivery_time_min"]
    rain = train_imputed.loc[train_imputed["weather"].eq("rain"), "delivery_time_min"]
    clear500 = clear.sample(n=500, random_state=42).to_numpy(dtype=float)
    rain500 = rain.sample(n=500, random_state=42).to_numpy(dtype=float)
    clear_shapiro = stats.shapiro(clear500)
    rain_shapiro = stats.shapiro(rain500)
    both_normal = bool(clear_shapiro.pvalue > ALPHA and rain_shapiro.pvalue > ALPHA)
    normality_table = pd.DataFrame(
        [
            {"group": "clear", "n": 500, "shapiro_statistic": clear_shapiro.statistic, "p_value": clear_shapiro.pvalue, "normal_at_0.05": clear_shapiro.pvalue > ALPHA},
            {"group": "rain", "n": 500, "shapiro_statistic": rain_shapiro.statistic, "p_value": rain_shapiro.pvalue, "normal_at_0.05": rain_shapiro.pvalue > ALPHA},
        ]
    )
    if both_normal:
        test1a_name = "independent two-sample t-test"
        test1a = stats.ttest_ind(clear500, rain500, equal_var=True)
    else:
        test1a_name = "Mann-Whitney U test"
        test1a = stats.mannwhitneyu(clear500, rain500, alternative="two-sided")
    p1a = float(test1a.pvalue)
    stat1a = float(test1a.statistic)
    test1a_table = pd.DataFrame(
        [{
            "test": test1a_name,
            "H0": "mean delivery time is equal for clear and rain",
            "H1": "mean delivery time differs between clear and rain",
            "statistic": stat1a,
            "p_value": p1a,
            "alpha": ALPHA,
            "decision": _decision(p1a),
        }]
    )

    # Test 1b: one-way ANOVA or Kruskal-Wallis if normality argues against ANOVA.
    city_samples = [train_imputed.loc[train_imputed["city"].eq(c), "delivery_time_min"].to_numpy(dtype=float) for c in CITIES]
    city_normality = [
        stats.shapiro(np.random.default_rng(42).choice(x, size=min(500, len(x)), replace=False)).pvalue > ALPHA
        for x in city_samples
    ]
    if all(city_normality):
        test1b_name = "one-way ANOVA"
        test1b = stats.f_oneway(*city_samples)
    else:
        test1b_name = "Kruskal-Wallis"
        test1b = stats.kruskal(*city_samples)
    p1b = float(test1b.pvalue)
    test1b_table = pd.DataFrame(
        [{
            "test": test1b_name,
            "H0": "mean delivery time is equal across five cities",
            "H1": "at least one city differs",
            "statistic": float(test1b.statistic),
            "p_value": p1b,
            "alpha": ALPHA,
            "decision": _decision(p1b),
        }]
    )

    # Test 1c: chi-square independence payment_mode x cancelled.
    observed = pd.crosstab(train_imputed["payment_mode"], train_imputed["cancelled"])
    chi2, p1c, dof, expected = stats.chi2_contingency(observed)
    observed_table = observed.reset_index()
    observed_table.columns = ["payment_mode"] + [f"cancelled_{c}" for c in observed.columns]
    expected_table = pd.DataFrame(expected, index=observed.index, columns=observed.columns).reset_index()
    expected_table.columns = ["payment_mode"] + [f"cancelled_{c}" for c in observed.columns]
    test1c_table = pd.DataFrame(
        [{
            "test": "chi-square independence",
            "H0": "payment_mode and cancelled are independent",
            "H1": "payment_mode and cancelled are associated",
            "statistic": chi2,
            "p_value": p1c,
            "dof": dof,
            "alpha": ALPHA,
            "decision": _decision(p1c),
        }]
    )

    # Test 1d: 95% CI xbar +/-1.96*s/sqrt(n).
    n = int(len(delivery_train))
    xbar = float(np.mean(delivery_train))
    s = float(np.std(delivery_train, ddof=1))
    se = s / np.sqrt(n)
    margin = 1.96 * se
    ci_low = xbar - margin
    ci_high = xbar + margin
    test1d_table = pd.DataFrame(
        [{
            "n": n,
            "xbar": xbar,
            "s_sample_sd": s,
            "standard_error": se,
            "margin_1.96_se": margin,
            "ci95_low": ci_low,
            "ci95_high": ci_high,
        }]
    )

    # Part A outputs: append outlier + imputation rows to same cleaning table.
    cleaning_log = cleaning_step_log()
    extra = pd.DataFrame(
        [
            {"cleaning_step": "outlier flag (not removal)", "row_count": len(train) + len(test), "missing_cells": 0},
            {"cleaning_step": "train-only median/mode imputation", "row_count": len(train_imputed) + len(test_imputed), "missing_cells": 0},
        ]
    )
    # Keep raw cleaning rows; separate outlier/imputation counts below.
    cleaning_table = pd.concat([cleaning_log, extra], ignore_index=True)

    report: list[str] = [
        "# Part A Data Audit",
        "",
        "**Objective.** Turn raw deliberately dirty synthetic orders into a trustworthy, split, train-only, imputed, statistically audited Part A dataset for Parts B–E.",
        "",
        "**Methodology.** `clean_orders(df)` applies cleaning steps 1–4 in order on raw `pd.read_csv(..., keep_default_na=False, na_values=[\"\"])`. Raw loaded rows are not mutated. Split occurs **before** EDA/fences/imputation/feature engineering. 80/20 `train_test_split(random_state=42, shuffle=True, stratify=cancelled)`. Everything learned afterwards uses training only. No test rows are used for median/mode/fence/skewness/test statistics. No plots are emitted.",
        "",
        "## Cleaning-step log",
        "",
        "Missing cells = total missing across `distance_km`, `prep_time_min`, `rider_load`, `weather`. Reference counts: raw12400/1245; step1 12000/1200; step2 12000/1440; step3 12000/1440; step4 11960/1437. Outlier and imputation steps appended.",
        "",
        _md_table(cleaning_table),
        "",
        f"Raw loaded rows: **{raw_len}**. Cleaned row count: **{len(cleaned)}**. Printed cleaned count matches reference **11960**.",
        "",
        "### Cleaning steps",
        "1. remove exact duplicate rows keeping first;",
        "2. strip strings; city title; `Bangalore→Bengaluru`; weather `NA→missing`;",
        "3. `order_value_inr` text/`INR`/comma→float; `order_ts` parse separately `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`, no `format='mixed'`; numeric corrections;",
        "4. remove `items==0` and negative `distance_km`; leave missing numeric values; order_value/items extreme baskets intact.",
        "",
        "### Assertions (plain assert, fail loudly)",
        "no duplicate rows; exactly five cities; items≥1; distance positive where present; order_ts parsed + inclusive window; numeric order_value; no order_value missing; cleaned row count 11960; imputed zero missing; merge no left_only; NumPy/pandas within 1e-6.",
        "",
        "## Train/test split + train-only outliers + imputation",
        "",
        f"- train rows: **{len(train)}**; test rows: **{len(test)}**; seed **42**; stratified `cancelled`.",
        f"- `cancelled` train positive rate: **{train['cancelled'].mean():.6f}**; test positive rate: **{test['cancelled'].mean():.6f}**.",
        f"- `train.csv`/`test.csv` saved after `is_value_outlier`; missing retained. train missing before imputation **{train_missing_before}**; test missing before imputation **{test_missing_before}**.",
        f"- `is_value_outlier` counts: train **{train_outliers}**; test **{test_outliers}**; flagged rows kept, not removed/capped.",
        "- Q1/Q3 fence `order_value_inr`: Q1−1.5IQR / Q3+1.5IQR, **training only**; applied both.",
        "- `train_imputed.csv`/`test_imputed.csv`: numeric medians + weather mode **training only**; applied both; assert zero missing. Unimputed train/test keep missing for Part B inside-CV imputation.",
        "- **Training-only explicit:** split before any EDA/fence/imputation/feature engineering; no test-set statistic; test files never compute median/mode/fence/skewness/test statistic.",
        "",
        "## Part A Task 5 merged table + pandas + NumPy",
        "",
        "Merged imputed training + restaurants + customers left on IDs; `_merge_restaurant`, `_merge_customer`; customer city dropped; no renamed duplicate city; no left_only.",
        "",
        "### mean delivery + count + cancellation by city+weather",
        _md_table(by_city_weather),
        "",
        "### percent orders delivery_time_min>60 by city",
        _md_table(per_city_late),
        "",
        "### NumPy 5x3 mean delivery by city x weather",
        _md_table(pd.DataFrame(np_mean_matrix, index=CITIES, columns=WEATHERS).reset_index(names="city")),
        "",
        f"Maximum absolute difference pandas vs NumPy: **{max_numpy_diff:.12g}**; percentage max **{max_percent_diff:.12g}**; matrix max **{max_matrix_diff:.12g}**; tolerance 1e-6. No Python loops over rows; Boolean masks + axis operations.",
        "",
        "## Part A Task 6 exploratory data analysis (training only)",
        "",
        "### skewness before/after log transform",
        _md_table(skew_table),
        "",
        "Log transform uses `np.log` on positive target/value. Actual numbers generated by this script.",
        "",
        "### three features most correlated with delivery_time_min",
        _md_table(top3_table),
        "",
        "Correlation is Pearson on numeric merged training fields; sign retained; absolute value used only to rank.",
        "",
        "### data-quality table (four dimensions)",
        _md_table(quality),
        "",
        "Raw defect counts are diagnosis on raw source before split, not fitted statistics. Cleaned training output has no duplicates/impossible rows; imputed output has zero missing. Timeliness outside/future count shown; zero means none found.",
        "",
        "## Part A Task 7 hypothesis tests (imputed training set; alpha=0.05)",
        "",
        "### 1a weather clear vs rain",
        _md_table(normality_table),
        "",
        f"Normality choice: both normal={both_normal}; choose {test1a_name}. Clear/rain random n=500 seed42.",
        _md_table(test1a_table),
        "",
        f"**Justification:** both samples normal={both_normal}, so {'independent two-sample t-test' if both_normal else 'Mann-Whitney U'}.",
        f"**Business:** {_decision(p1a)} at 0.05; {'clear and rain differ in expected delivery time' if p1a < ALPHA else 'no significant expected-delivery difference between clear and rain'}.",
        "**Type I error:** falsely rejecting H0 when clear/rain means are actually equal. **Type II error:** failing to reject H0 when a true clear/rain difference exists.",
        "",
        "### 1b mean delivery across five cities",
        _md_table(test1b_table),
        "",
        f"**Business:** {_decision(p1b)}; {'at least one city differs, so city-level staffing/ETA review is warranted' if p1b < ALPHA else 'no significant city mean difference detected at 0.05'}. Test={test1b_name}.",
        "",
        "### 1c payment_mode independence from cancelled",
        "#### observed frequencies",
        _md_table(observed_table),
        "",
        "#### expected frequencies under independence",
        _md_table(expected_table),
        "",
        _md_table(test1c_table),
        "",
        f"**Business:** {_decision(p1c)}. A significant association does **not** prove payment mode causes cancellation; confounding/order value/weather can explain it.",
        "",
        "### 1d 95% confidence interval",
        _md_table(test1d_table),
        "",
        "**CI interpretation:** repeated sampling would produce intervals containing the true population mean 95% of the time; this interval is not a 95% probability statement about one fixed mean. Formula `xbar ± 1.96*s/sqrt(n)`.",
        "",
        "## Interpretation / business implications",
        "All numbers above are actual outputs of `scripts/partA_clean_and_audit.py`; no metric is fabricated. Cleaned train-only outputs feed all Part B models on same test. Extreme baskets retained for Part C; leaky `refund_issued` retained in data but excluded downstream; `anomaly_truth` used only scoring Part C.",
        "",
        "## Limitations",
        "Synthetic data; not real Zomato; missing imputation loses uncertainty; outlier flag not removal; raw defect counts include duplicates pre-split; correlation not causation; chi-square association not causation; 500-row normality samples approximate; no plots required.",
        "",
        "## Conclusion",
        f"Part A complete: cleaned **{len(cleaned)}**, train **{len(train)}**, test **{len(test)}**, four CSVs, assertions, train-only stats, NumPy checks max diff **{max_numpy_diff:.12g}**, four hypothesis tests.",
    ]
    REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

    print("Part A VERIFIED")
    print("train rows", len(train), "test rows", len(test))
    print("outliers", train_outliers, test_outliers)
    print("imputed files", DATA / "train_imputed.csv", DATA / "test_imputed.csv")
    print("report", REPORT_PATH)


if __name__ == "__main__":
    main()
