"""Run Part C Task C5 only: item-based restaurant recommendations.

Reads `data/interactions.csv`, `data/restaurants.csv` read-only; validates actual IDs.
Exact seed42 random20% holdout; two test RMSE values + observed sparsity; refit all;
top-5 previously unrated restaurants for users 1,2,3. No artifacts; no C1-C4/D/E.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.customer_intelligence import C5_RECOMMENDATION_USERS, C5_TOP_K, run_c5_restaurant_recommendations

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA = PROJECT_ROOT / "data"


def main() -> None:
    interactions_path = DATA / "interactions.csv"
    restaurants_path = DATA / "restaurants.csv"
    interactions = pd.read_csv(interactions_path).reset_index(drop=True)
    restaurants = pd.read_csv(restaurants_path).reset_index(drop=True)
    interactions_before = interactions.copy(deep=True)
    restaurants_before = restaurants.copy(deep=True)

    result = run_c5_restaurant_recommendations(interactions, restaurants, recommendation_users=C5_RECOMMENDATION_USERS)
    pd.testing.assert_frame_equal(interactions, interactions_before)
    pd.testing.assert_frame_equal(restaurants, restaurants_before)

    print("Part C C5 item-based collaborative filtering; no artifacts; no other Part C/D/E work")
    print("restaurant checks", result["restaurant_id_source"], "validated restaurants.restaurant_id", len(restaurants))
    print("interaction checks", result["user_id_source"], "integer ratings1..5 no duplicates no missing")
    print("n_ratings", result["n_ratings"], "n_users", result["n_users"], "n_restaurants", result["n_restaurants"], "n_cells", result["n_cells"])
    print(f"Matrix sparsity: {result['sparsity']:.12f}")
    print("Matrix shape train", result["matrix_shape_train"], "full", result["matrix_shape_full"])
    print("Split", "test_size=0.2 random_state=42 shuffle=True no stratification", "train", result["train_count"], "test", result["test_count"])
    print("Fitted only on 80% training; global_mean + user_mean + C + S; holdout not used in fitting")
    print(f"Global-mean RMSE: {result['global_rmse']:.12f}")
    print(f"Item-based RMSE: {result['item_rmse']:.12f}")
    print("Lower predictor:", result["lower_predictor"])
    print("Explanation:", result["comparison_reason"])
    print("Final refit on all interactions; recalculated user_mean + global_mean + C + S; exclude anywhere-rated; k=5")
    print(f"Ordering (-round(predicted_rating,6), restaurant_id); score all eligible; k={C5_TOP_K}")

    recommendations = result["recommendations"]
    for user_id in C5_RECOMMENDATION_USERS:
        print(f"\nTop-{C5_TOP_K} recommendations for user {user_id}")
        print("restaurant_id,predicted_rating")
        for recommendation in recommendations[int(user_id)]:
            print(f"{int(recommendation['restaurant_id'])},{float(recommendation['predicted_rating']):.12g}")


if __name__ == "__main__":
    main()
