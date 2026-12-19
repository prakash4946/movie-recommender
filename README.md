# Movie Recommender — Matrix Factorisation from Scratch

Predict movie ratings and generate top-N recommendations using matrix
factorisation trained with stochastic gradient descent, implemented
directly in numpy (no recommender library).

## Problem

Given sparse user–item ratings, predict how a user would rate items
they have not seen, and rank the unseen catalogue for them. This is
the classic collaborative-filtering setup behind movie/music/product
recommendations.

## Approach

- **Data (synthetic, honestly labelled):** 30,000 ratings from 300
  users × 200 items, generated from known latent factors (rank 8) plus
  user/item biases and Gaussian noise, clipped to a 1–5 half-star
  scale. Users preferentially rate items they expect to like
  (selection bias), as in real catalogues. The generative process is
  exactly what matrix factorisation assumes, so this is a clean test
  bed for the algorithm — not evidence about real MovieLens data.
- **Model:** `rating_hat(u,i) = mu + b_u + b_i + p_u · q_i` with 16
  latent factors, trained by SGD on squared error with L2
  regularisation (simultaneous factor updates, 40 epochs).
- **Evaluation:** held-out RMSE against a global-mean baseline and a
  stronger user+item-mean baseline; precision@10 against held-out
  "likes" (test ratings ≥ 4), compared with a popularity baseline.

## How to run

```bash
pip install -r requirements.txt
python3 train.py                          # writes results.json
python3 -m unittest discover -s tests
```

## Results (actual run, seed 42 — see `results.json`)

| Metric | Value |
|---|---|
| Test RMSE (matrix factorisation) | **0.547** |
| Test RMSE (global-mean baseline) | 0.925 |
| Test RMSE (user+item-mean baseline) | 0.847 |
| Precision@10 (held-out likes, 298 users) | **0.268** |
| Precision@10 (popularity baseline) | 0.143 |

The model cuts RMSE by ~41% versus predicting the mean, and its
top-10 lists contain held-out likes at nearly twice the rate of
recommending popular items to everyone. Example top recommendations
for user 0 are in `results.json`.

## Limitations

- Synthetic data generated from the model's own assumptions; real
  ratings have cold-start users/items, temporal drift, implicit
  feedback, and popularity/exposure bias that this setup ignores.
- No cold-start handling, no content features, no ranking loss
  (e.g. BPR), and hyperparameters were set by hand rather than tuned
  on a validation split.
- Pure-Python SGD loop: fine at this scale, too slow for millions of
  ratings without vectorisation/numba or a library such as implicit
  or LightFM.
