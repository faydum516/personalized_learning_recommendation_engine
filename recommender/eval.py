from __future__ import annotations

import numpy as np
import pandas as pd

from recommender.engine import ConstraintProfile, RecommendationEngine


def _intra_list_diversity(course_ids: list[str], sim_fn) -> float:
    if len(course_ids) < 2:
        return 0.0
    pairs = 0
    total = 0.0
    for i in range(len(course_ids)):
        for j in range(i + 1, len(course_ids)):
            total += 1.0 - sim_fn(course_ids[i], course_ids[j])
            pairs += 1
    return total / pairs if pairs else 0.0


def leave_one_out_hit_rate(
    engine: RecommendationEngine,
    user_id: int,
    *,
    top_n: int = 8,
    min_rating: float = 4.0,
    **rank_kwargs,
) -> dict[str, float]:
    """Hide one liked item, re-rank, measure whether it appears in top-N."""
    ratings = engine.user_rating_vector_dict(user_id)
    held = [(cid, r) for cid, r in ratings.items() if r >= min_rating]
    if not held:
        return {"trials": 0.0, "hit_rate": float("nan"), "mean_rank": float("nan")}

    hits = 0
    ranks: list[int] = []
    constraints = rank_kwargs.pop("constraints", None) or ConstraintProfile()

    for cid, _ in held:
        altered = engine.ratings.copy()
        j = engine._id_idx[cid]
        altered[user_id, j] = 0.0

        shadow = RecommendationEngine.__new__(RecommendationEngine)
        shadow.courses_df = engine.courses_df
        shadow.ratings = altered
        shadow.user_meta = engine.user_meta
        shadow.prereq_edges = engine.prereq_edges
        shadow._course_ids = engine._course_ids
        shadow._id_idx = engine._id_idx
        shadow._global_mean = float(np.mean(altered[altered > 0])) if (altered > 0).any() else engine._global_mean
        shadow._vect = engine._vect
        shadow._cmf = engine._cmf
        shadow._item_sim = engine._item_sim

        rec_df, _ = shadow.rank_for_user(user_id, top_n=top_n, constraints=constraints, **rank_kwargs)
        order = rec_df["course_id"].tolist() if not rec_df.empty else []
        if cid in order:
            hits += 1
            ranks.append(order.index(cid) + 1)

    trials = len(held)
    return {
        "trials": float(trials),
        "hit_rate": hits / trials,
        "mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
    }


def cohort_metrics(
    engine: RecommendationEngine,
    *,
    top_n: int = 8,
    **rank_kwargs,
) -> pd.DataFrame:
    rows = []
    for meta in engine.user_meta:
        uid = meta["user_id"]
        loo = leave_one_out_hit_rate(engine, uid, top_n=top_n, **rank_kwargs)
        rec_df, _ = engine.rank_for_user(uid, top_n=top_n, **rank_kwargs)
        domains = rec_df["domain"].nunique() if not rec_df.empty else 0
        div = _intra_list_diversity(rec_df["course_id"].tolist(), engine._item_similarity) if not rec_df.empty else 0.0
        rows.append(
            {
                "user_id": uid,
                "archetype": meta["label"],
                "loo_hit_rate": loo["hit_rate"],
                "loo_trials": loo["trials"],
                "mean_hit_rank": loo["mean_rank"],
                "domain_coverage": domains,
                "intra_list_diversity": div,
                "list_size": len(rec_df),
            }
        )
    return pd.DataFrame(rows)


def latent_reconstruction_error(engine: RecommendationEngine, n_components: int = 8) -> float:
    observed = engine.ratings > 0
    recon = engine.latent_matrix(n_components=n_components)
    diff = engine.ratings[observed] - recon[observed]
    return float(np.sqrt(np.mean(diff**2)))
