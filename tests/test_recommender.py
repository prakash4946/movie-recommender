import unittest

import numpy as np

from src.data import generate_ratings, held_out_likes, train_test_split
from src.evaluate import mean_baseline_rmse, precision_at_k, rmse
from src.model import MatrixFactorisation


class TestData(unittest.TestCase):
    def test_ratings_in_range_and_deduplicated(self):
        data = generate_ratings(n_users=20, n_items=15, n_ratings=200, seed=1)
        self.assertTrue(data.frame["rating"].between(1.0, 5.0).all())
        self.assertFalse(data.frame.duplicated(["user_id", "item_id"]).any())

    def test_split_sizes(self):
        data = generate_ratings(n_users=20, n_items=15, n_ratings=200, seed=1)
        train, test = train_test_split(data, test_fraction=0.25)
        self.assertEqual(len(train) + len(test), len(data.frame))
        self.assertEqual(len(test), int(len(data.frame) * 0.25))


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_ratings(n_users=60, n_items=40, n_ratings=1800, seed=3)
        cls.train, cls.test = train_test_split(cls.data)
        cls.model = MatrixFactorisation(60, 40, n_epochs=25).fit(cls.train)

    def test_training_rmse_decreases(self):
        hist = self.model.train_rmse_history
        self.assertLess(hist[-1], hist[0])

    def test_beats_mean_baseline(self):
        model_rmse = rmse(self.test["rating"].to_numpy(), self.model.predict(self.test))
        self.assertLess(model_rmse, mean_baseline_rmse(self.train, self.test))

    def test_recommendations_exclude_seen_and_sorted(self):
        seen = set(self.train.loc[self.train["user_id"] == 0, "item_id"].astype(int))
        recs = self.model.recommend(0, seen, n=10)
        self.assertEqual(len(recs), 10)
        self.assertTrue(all(item not in seen for item, _ in recs))
        scores = [s for _, s in recs]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_precision_at_k_in_unit_interval(self):
        likes = held_out_likes(self.test)
        p, n = precision_at_k(self.model, self.train, likes, k=10)
        self.assertGreater(n, 0)
        self.assertTrue(0.0 <= p <= 1.0)


if __name__ == "__main__":
    unittest.main()
