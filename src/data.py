"""Synthetic movie-rating data generation.

The data are *synthetic*: ratings are drawn from known latent user/item
factors plus user/item biases and Gaussian noise, then clipped to the
1--5 star scale.  This gives a ground-truth generative process that a
matrix-factorisation model is well specified for, which makes it a clean
test bed for the algorithm -- but it is not a substitute for real
MovieLens-style data (see README limitations).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RatingsData:
    """Container for a ratings table plus its dimensions."""

    frame: pd.DataFrame  # columns: user_id, item_id, rating
    n_users: int
    n_items: int


def generate_ratings(
    n_users: int = 300,
    n_items: int = 200,
    n_ratings: int = 30000,
    true_rank: int = 8,
    noise_std: float = 0.45,
    seed: int = 42,
) -> RatingsData:
    """Generate synthetic ratings from latent factors.

    Each user preferentially rates items they are likely to enjoy
    (selection bias, as in real catalogues): candidate items are sampled
    with probability increasing in the true latent score.  Without this,
    uniformly random user/item pairs would make 'held-out likes' almost
    impossible to recommend in a top-10 list.
    """
    rng = np.random.default_rng(seed)
    user_factors = rng.normal(0.0, 0.55, size=(n_users, true_rank))
    item_factors = rng.normal(0.0, 0.55, size=(n_items, true_rank))
    user_bias = rng.normal(0.0, 0.35, size=n_users)
    item_bias = rng.normal(0.0, 0.35, size=n_items)
    global_mean = 3.4

    true_scores = (
        global_mean
        + user_bias[:, None]
        + item_bias[None, :]
        + user_factors @ item_factors.T
    )

    # Sample (user, item) pairs with selection bias toward liked items.
    users = rng.integers(0, n_users, size=n_ratings * 3)
    items = rng.integers(0, n_items, size=n_ratings * 3)
    scores = true_scores[users, items]
    keep_prob = 1.0 / (1.0 + np.exp(-(scores - 3.2)))
    keep = rng.random(len(users)) < keep_prob
    users, items = users[keep], items[keep]

    # Deduplicate pairs, then take the requested number.
    pairs = pd.DataFrame({"user_id": users, "item_id": items})
    pairs = pairs.drop_duplicates().head(n_ratings).reset_index(drop=True)
    latent = true_scores[pairs["user_id"].to_numpy(), pairs["item_id"].to_numpy()]
    ratings = latent + rng.normal(0.0, noise_std, size=len(pairs))
    pairs["rating"] = np.clip(np.round(ratings * 2) / 2, 1.0, 5.0)  # half stars
    return RatingsData(frame=pairs, n_users=n_users, n_items=n_items)


def train_test_split(
    data: RatingsData, test_fraction: float = 0.2, seed: int = 7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random row-wise split (every user/item still appears in train)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data.frame))
    n_test = int(len(data.frame) * test_fraction)
    test_idx, train_idx = order[:n_test], order[n_test:]
    train = data.frame.iloc[train_idx].reset_index(drop=True)
    test = data.frame.iloc[test_idx].reset_index(drop=True)
    return train, test


def held_out_likes(test: pd.DataFrame, threshold: float = 4.0) -> dict[int, set[int]]:
    """Map user -> set of test items they rated >= threshold ('likes')."""
    likes: dict[int, set[int]] = {}
    liked = test[test["rating"] >= threshold]
    for user, item in zip(liked["user_id"], liked["item_id"]):
        likes.setdefault(int(user), set()).add(int(item))
    return likes
