"""Train the matrix-factorisation recommender and write results.json."""
from __future__ import annotations

import json
from pathlib import Path

from src.data import generate_ratings, held_out_likes, train_test_split
from src.evaluate import (
    mean_baseline_rmse,
    popularity_precision_at_k,
    precision_at_k,
    rmse,
    user_item_mean_baseline_rmse,
)
from src.model import MatrixFactorisation


def main() -> dict:
    data = generate_ratings()
    train, test = train_test_split(data)
    model = MatrixFactorisation(data.n_users, data.n_items).fit(train)

    test_rmse = rmse(test["rating"].to_numpy(), model.predict(test))
    likes = held_out_likes(test, threshold=4.0)
    p_at_10, n_users_eval = precision_at_k(model, train, likes, k=10)
    pop_p_at_10 = popularity_precision_at_k(train, likes, data.n_items, k=10)

    # Example recommendations for user 0 (items are synthetic ids).
    seen0 = set(train.loc[train["user_id"] == 0, "item_id"].astype(int))
    example = [
        {"item_id": item, "predicted_rating": round(score, 3)}
        for item, score in model.recommend(0, seen0, n=10)
    ]

    results = {
        "data": "synthetic (latent-factor generative process, seed=42)",
        "n_users": data.n_users,
        "n_items": data.n_items,
        "n_ratings": int(len(data.frame)),
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "model": "matrix factorisation, SGD, 16 factors, 40 epochs",
        "test_rmse": round(test_rmse, 4),
        "global_mean_baseline_rmse": round(mean_baseline_rmse(train, test), 4),
        "user_item_mean_baseline_rmse": round(
            user_item_mean_baseline_rmse(train, test), 4
        ),
        "final_train_rmse": round(model.train_rmse_history[-1], 4),
        "precision_at_10": round(p_at_10, 4),
        "popularity_precision_at_10": round(pop_p_at_10, 4),
        "users_evaluated_for_precision": n_users_eval,
        "example_recommendations_user_0": example,
    }
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
