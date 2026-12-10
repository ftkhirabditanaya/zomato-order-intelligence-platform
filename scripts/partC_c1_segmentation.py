"""Run Part C Task C1 only: K-Means K=2..7 + exact WCSS/Dunn table.

Reads `data/customers.csv` read-only. Prints six rows + suggested follow-up analysis;
does not create reports, models, plots, datasets, or modify Part A/B. No C2-C5.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.customer_intelligence import C1_FEATURES, DEFAULT_K_VALUES, N_INIT, RANDOM_STATE, run_c1_segmentation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CUSTOMERS_PATH = PROJECT_ROOT / "data" / "customers.csv"


def markdown_table(headers: list[str], rows: list[list[object]], *, digits: int = 6) -> str:
    """Small Markdown formatter without optional `tabulate` dependency."""
    def fmt(value: object) -> str:
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out.extend("| " + " | ".join(fmt(v) for v in row) + " |" for row in rows)
    return "\n".join(out)


def main() -> None:
    customers = pd.read_csv(CUSTOMERS_PATH)  # read-only
    customers_before = customers.copy(deep=True)
    result = run_c1_segmentation(customers, k_values=DEFAULT_K_VALUES)
    table = result["results"]
    assert len(table) == len(DEFAULT_K_VALUES) == 6
    assert table["K"].tolist() == list(DEFAULT_K_VALUES) == [2, 3, 4, 5, 6, 7]
    assert table.columns.tolist() == ["K", "WCSS", "Dunn"]
    assert table.select_dtypes(include="number").notna().all().all()
    assert result["original_unscaled"].columns.tolist() == list(C1_FEATURES)
    assert result["X_scaled"].shape == (len(customers), len(C1_FEATURES))
    pd.testing.assert_frame_equal(customers, customers_before)

    print("Part C C1 K-Means; features=" + ",".join(C1_FEATURES))
    print(f"excluded=customer_id,city + all unrelated columns; n_init={N_INIT}; random_state={RANDOM_STATE}; other KMeans defaults")
    print("distance=Euclidean; WCSS=inertia_; Dunn=min inter-cluster / max intra-cluster actual pairwise distance")
    print("K VALUES", DEFAULT_K_VALUES, "n_customers", len(customers))
    print("SIX ROW TABLE")
    print(markdown_table(["K", "WCSS", "Dunn"], [[int(r.K), float(r.WCSS), float(r.Dunn)] for r in table.itertuples(index=False)]))

    print("FULL PRECISION")
    print(table.to_json(orient="records", double_precision=15))
    print("C1 ACTUAL TABLE ONLY; choose K after inspecting WCSS elbow + Dunn; no K hard-coded; no C2-C5")


if __name__ == "__main__":
    main()
