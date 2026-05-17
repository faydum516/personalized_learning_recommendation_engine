from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def _center_mask(matrix: np.ndarray) -> np.ndarray:
    out = matrix.astype(np.float64).copy()
    for i in range(out.shape[0]):
        rated = out[i] > 0
        if rated.any():
            out[i, rated] -= out[i, rated].mean()
    out[out == 0] = np.nan
    return out


def user_user_scores(
    user_id: int,
    ratings_matrix: np.ndarray,
    k_neighbors: int = 4,
    shrink: float = 5.0,
) -> tuple[np.ndarray, list[tuple[int, float]]]:
    """Predict item utilities for one user using shrinkage-weighted neighbor aggregation."""
    centered = np.nan_to_num(_center_mask(ratings_matrix), nan=0.0)
    sims = cosine_similarity(centered)
    np.fill_diagonal(sims, 0.0)
    n_items = ratings_matrix.shape[1]
    scores = np.zeros(n_items, dtype=np.float64)

    neighbors: list[tuple[int, float]] = []
    ranked = sorted(enumerate(sims[user_id]), key=lambda t: t[1], reverse=True)
    for v, sv in ranked:
        if v == user_id or sv <= 0:
            continue
        neighbors.append((v, sv))
        if len(neighbors) >= k_neighbors:
            break

    baseline = (
        ratings_matrix[user_id][ratings_matrix[user_id] > 0].mean()
        if (ratings_matrix[user_id] > 0).any()
        else 3.0
    )

    for j in range(n_items):
        num = 0.0
        den = shrink
        for v, sv in neighbors:
            r = ratings_matrix[v, j]
            if r <= 0:
                continue
            num += sv * centered[v, j]
            den += abs(sv)
        scores[j] = baseline + num / den if den > shrink else baseline

    return np.clip(scores, 1.0, 5.0), neighbors


def popularity_prior(ratings_matrix: np.ndarray) -> np.ndarray:
    denom = np.maximum((ratings_matrix > 0).sum(axis=0), 1)
    totals = ratings_matrix.sum(axis=0)
    return totals / denom
