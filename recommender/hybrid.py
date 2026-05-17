from __future__ import annotations

import numpy as np


def min_max_norm(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi - lo < 1e-9:
        return np.ones_like(x)
    return (x - lo) / (hi - lo)


def maximal_marginal_relevance(candidate_ids: list[str], relevance: dict[str, float], sim_fn, k: float, limit: int) -> list[tuple[str, float]]:
    """Greedy MMR diversification."""
    selected: list[str] = []
    remaining = set(candidate_ids)
    mmr_scores: list[tuple[str, float]] = []
    while remaining and len(selected) < limit:
        best_id, best_val = None, -1e18
        for cid in sorted(remaining):
            rel = relevance[cid]
            if not selected:
                score = rel
            else:
                max_sim = max(sim_fn(cid, s) for s in selected)
                score = k * rel - (1.0 - k) * max_sim
            if score > best_val:
                best_id, best_val = cid, score
        if best_id is None:
            break
        remaining.remove(best_id)
        selected.append(best_id)
        mmr_scores.append((best_id, float(best_val)))
    return mmr_scores


def explain_breakdown(weights: dict[str, float], parts: dict[str, dict[str, float]], course_id: str) -> dict[str, float]:
    return {name: weights[name] * parts[name].get(course_id, 0.0) for name in weights}
