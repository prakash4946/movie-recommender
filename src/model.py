"""Matrix factorisation trained with stochastic gradient descent.

Model:  rating_hat(u, i) = mu + b_u + b_i + p_u . q_i

Optimised by SGD on squared error with L2 regularisation, implemented
directly in numpy (no recommender library).  Updates for a single
observation use the pre-update factor vectors for both gradients, which
is the standard simultaneous-update form.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class MatrixFactorisation:
    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 16,
        learning_rate: float = 0.02,
        reg: float = 0.02,
        n_epochs: int = 40,
        seed: int = 0,
    ) -> None:
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.learning_rate = learning_rate
        self.reg = reg
        self.n_epochs = n_epochs
        self.rng = np.random.default_rng(seed)
        self.global_mean = 0.0
        self.user_bias = np.zeros(n_users)
        self.item_bias = np.zeros(n_items)
        scale = 0.1
        self.user_factors = self.rng.normal(0, scale, (n_users, n_factors))
        self.item_factors = self.rng.normal(0, scale, (n_items, n_factors))
        self.train_rmse_history: list[float] = []

    def predict_one(self, user: int, item: int) -> float:
        return float(
            self.global_mean
            + self.user_bias[user]
            + self.item_bias[item]
            + self.user_factors[user] @ self.item_factors[item]
        )

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        users = frame["user_id"].to_numpy()
        items = frame["item_id"].to_numpy()
        dots = np.einsum(
            "ij,ij->i", self.user_factors[users], self.item_factors[items]
        )
        return self.global_mean + self.user_bias[users] + self.item_bias[items] + dots

    def score_all_items(self, user: int) -> np.ndarray:
        """Predicted rating of every item for one user (for top-N)."""
        return (
            self.global_mean
            + self.user_bias[user]
            + self.item_bias
            + self.item_factors @ self.user_factors[user]
        )

    def fit(self, train: pd.DataFrame) -> "MatrixFactorisation":
        self.global_mean = float(train["rating"].mean())
        users = train["user_id"].to_numpy()
        items = train["item_id"].to_numpy()
        ratings = train["rating"].to_numpy(dtype=float)
        lr, reg = self.learning_rate, self.reg
        for _epoch in range(self.n_epochs):
            order = self.rng.permutation(len(ratings))
            for idx in order:
                u, i, r = users[idx], items[idx], ratings[idx]
                p = self.user_factors[u]
                q = self.item_factors[i]
                err = r - (
                    self.global_mean + self.user_bias[u] + self.item_bias[i] + p @ q
                )
                # Simultaneous updates: use copies of p and q.
                p_new = p + lr * (err * q - reg * p)
                q_new = q + lr * (err * p - reg * q)
                self.user_factors[u] = p_new
                self.item_factors[i] = q_new
                self.user_bias[u] += lr * (err - reg * self.user_bias[u])
                self.item_bias[i] += lr * (err - reg * self.item_bias[i])
            preds = self.predict(train)
            self.train_rmse_history.append(
                float(np.sqrt(np.mean((ratings - preds) ** 2)))
            )
        return self

    def recommend(
        self, user: int, seen_items: set[int], n: int = 10
    ) -> list[tuple[int, float]]:
        """Top-N unseen items for a user, as (item_id, predicted rating)."""
        scores = self.score_all_items(user)
        if seen_items:
            scores = scores.copy()
            scores[list(seen_items)] = -np.inf
        top = np.argpartition(-scores, n)[:n]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]
