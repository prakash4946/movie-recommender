"""Evaluation metrics: RMSE against baselines and precision@k."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .model import MatrixFactorisation


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def mean_baseline_rmse(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """Predict the global training mean for every test rating."""
    return rmse(test["rating"].to_numpy(), np.full(len(test), train["rating"].mean()))


def user_item_mean_baseline_rmse(train: pd.DataFrame, test: pd.DataFrame) -> float:
    """Stronger baseline: mu + (user mean - mu) + (item mean - mu)."""
    mu = train["rating"].mean()
    user_mean = train.groupby("user_id")["rating"].mean()
    item_mean = train.groupby("item_id")["rating"].mean()
    preds = (
        mu
        + test["user_id"].map(user_mean).fillna(mu).to_numpy() - mu
        + test["item_id"].map(item_mean).fillna(mu).to_numpy() - mu
    )
    return rmse(test["rating"].to_numpy(), preds)


def precision_at_k(
    model: MatrixFactorisation,
    train: pd.DataFrame,
    likes: dict[int, set[int]],
    k: int = 10,
) -> tuple[float, int]:
    """Mean precision@k over users with at least one held-out like.

    A recommended item counts as a hit if it is in the user's held-out
    like set.  Items seen in training are excluded from recommendations.
    Returns (mean precision, number of users evaluated).
    """
    seen: dict[int, set[int]] = {}
    for user, item in zip(train["user_id"], train["item_id"]):
        seen.setdefault(int(user), set()).add(int(item))
    precisions = []
    for user, liked in likes.items():
        recs = model.recommend(user, seen.get(user, set()), n=k)
        hits = sum(1 for item, _ in recs if item in liked)
        precisions.append(hits / k)
    if not precisions:
        return 0.0, 0
    return float(np.mean(precisions)), len(precisions)


def popularity_precision_at_k(
    train: pd.DataFrame, likes: dict[int, set[int]], n_items: int, k: int = 10
) -> float:
    """Baseline: recommend the globally most-rated unseen items to everyone."""
    popularity = train.groupby("item_id").size().reindex(range(n_items), fill_value=0)
    ranked = popularity.sort_values(ascending=False).index.to_numpy()
    seen: dict[int, set[int]] = {}
    for user, item in zip(train["user_id"], train["item_id"]):
        seen.setdefault(int(user), set()).add(int(item))
    precisions = []
    for user, liked in likes.items():
        recs = [i for i in ranked if i not in seen.get(user, set())][:k]
        precisions.append(sum(1 for i in recs if i in liked) / k)
    return float(np.mean(precisions)) if precisions else 0.0
