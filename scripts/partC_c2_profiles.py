"""Run Part C Task C2 only: K=3 profiles + four-component PCA.

Reads `data/customers.csv` read-only. Prints actual verified tables; creates no report,
model, plot, dataset, or other artifact. C3-C5 are not implemented.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from scripts.partC_c1_segmentation import markdown_table
from src.customer_intelligence import C2_SELECTED_K, run_c2_profiling

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CUSTOMERS_PATH = PROJECT_ROOT / "data" / "customers.csv"


def main() -> None:
    customers = pd.read_csv(CUSTOMERS_PATH)
    customers_before = customers.copy(deep=True)
    result = run_c2_profiling(customers, n_clusters=C2_SELECTED_K)
    pd.testing.assert_frame_equal(customers, customers_before)

    print("Part C C2; selected K", result["selected_K"], "C1 KMeans n_init=10 random_state=42 other defaults")
    print("clustering + PCA features", "monthly_orders,avg_order_value_inr,promo_share,late_night_share")
    print("original unscaled profiles; size + means; segment IDs retained; action per segment")

    profile = result["segment_profile"]
    print("\n1 SEGMENT PROFILE")
    print(_format_table(profile))

    variance = result["pca_explained_variance"]
    print("\n2 PCA EXPLAINED VARIANCE; PC1 PC2 PC3 PC4; PCA(n_components=4); individual + cumulative")
    print(_format_table(variance, digits=9))

    print("\n3 CUMULATIVE EXPLAINED VARIANCE")
    print(",".join(f"{value:.9f}" for value in result["cumulative_explained_variance"]))

    print("\n4 n_components_for_95%", result["n_components_for_95%"])

    print("\n5 TRANSFORMED CLUSTER CENTRES; pca.transform(kmeans.cluster_centers_)[:, :2]; ordered cluster")
    print(_format_table(result["cluster_centre_pca"], digits=9))

    print("\n6 PCA LIMITATIONS (exactly two sentences)")
    for number, sentence in enumerate(result["pca_limitations"], start=1):
        print(f"{number}. {sentence}")

    print("\nC2 ONLY; no C3-C5; no artifacts")


def _format_table(df: pd.DataFrame, *, digits: int = 6) -> str:
    """Markdown table; strings safe; no optional `tabulate`; no hidden scaffolding."""
    rows: list[list[object]] = []
    for raw_row in df.to_dict("records"):
        row: list[object] = []
        for value in raw_row.values():
            if isinstance(value, np.generic):
                value = value.item()
            # `markdown_table` formats Python ints/floats + strings; preserve values.
            row.append(value)
        rows.append(row)
    # Reuse C1's tested Markdown renderer without changing C1.
    return markdown_table(df.columns.tolist(), rows, digits=digits)


if __name__ == "__main__":
    main()
