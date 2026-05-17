from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from recommender.collaborative import popularity_prior, user_user_scores
from recommender.content import build_tfidf_matrix, content_similarity_scores
from recommender.data import load_engine_data
from recommender.factorization import latent_scores
from recommender.graph_rules import completed_course_ids, feasible_next_courses
from recommender.hybrid import explain_breakdown, maximal_marginal_relevance, min_max_norm


@dataclass(slots=True)
class ConstraintProfile:
    max_duration_h: float | None = None
    min_difficulty: int | None = None
    max_difficulty: int | None = None
    allowed_modalities: set[str] | None = None
    forbid_seen: bool = True
    prerequisite_strict: bool = True


class RecommendationEngine:
    """Orchestrates graph constraints, TF-IDF content signals, latent factors, collaborative neighbors, popularity, hybrid fusion + MMR."""

    def __init__(self, seed: int = 42):
        self.courses_df, self.ratings, self.user_meta, self.prereq_edges = load_engine_data(seed)
        self._course_ids = self.courses_df["course_id"].tolist()
        self._id_idx = {c: i for i, c in enumerate(self._course_ids)}
        self._global_mean = float(np.mean(self.ratings[self.ratings > 0]))

        self._vect, self._cmf = build_tfidf_matrix(self.courses_df["keywords"].tolist())
        self._item_sim = cosine_similarity(self._cmf)

    def user_rating_vector_dict(self, user_id: int) -> dict[str, float]:
        row = self.ratings[user_id]
        out: dict[str, float] = {}
        for cid in self._course_ids:
            v = row[self._id_idx[cid]]
            out[cid] = float(v) if v > 0 else 0.0
        return out

    def latent_matrix(self, n_components: int = 6) -> np.ndarray:
        return latent_scores(self.ratings, n_components=n_components, global_mean=self._global_mean)

    def similar_courses_content(self, course_id: str, top_n: int = 8) -> pd.DataFrame:
        sims = self._item_sim[self._id_idx[course_id]]
        ranked = sorted(
            ((self._course_ids[j], float(sims[j])) for j in range(len(self._course_ids)) if self._course_ids[j] != course_id),
            key=lambda t: t[1],
            reverse=True,
        )[:top_n]
        ids = [r[0] for r in ranked]
        subset = self.courses_df.set_index("course_id").loc[ids].reset_index()
        subset.insert(2, "content_similarity", [r[1] for r in ranked])
        return subset

    def _passes_hard_filters(self, row: pd.Series, constraints: ConstraintProfile, ratings_row: dict[str, float]) -> bool:
        cid = row["course_id"]
        if constraints.forbid_seen and ratings_row.get(cid, 0.0) > 0:
            return False
        if constraints.max_duration_h is not None and row["duration_h"] > constraints.max_duration_h:
            return False
        if constraints.min_difficulty is not None and row["difficulty"] < constraints.min_difficulty:
            return False
        if constraints.max_difficulty is not None and row["difficulty"] > constraints.max_difficulty:
            return False
        if constraints.allowed_modalities is not None and row["modality"] not in constraints.allowed_modalities:
            return False
        return True

    def _item_similarity(self, i: str, j: str) -> float:
        return float(self._item_sim[self._id_idx[i]][self._id_idx[j]])

    def rank_for_user(
        self,
        user_id: int,
        *,
        content_weight: float = 0.35,
        collab_weight: float = 0.35,
        latent_weight: float = 0.2,
        popularity_weight: float = 0.1,
        k_neighbors: int = 5,
        latent_components: int = 8,
        mmr_lambda: float = 0.65,
        top_n: int = 8,
        constraints: ConstraintProfile | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        constraints = constraints or ConstraintProfile()

        ratings_dict = self.user_rating_vector_dict(user_id)
        completed = completed_course_ids(ratings_dict)
        prereq_course_set = set(self._course_ids)
        feasible = (
            feasible_next_courses(prereq_course_set, self.prereq_edges, completed)
            if constraints.prerequisite_strict
            else prereq_course_set.copy()
        )

        liked = [cid for cid, r in ratings_dict.items() if r >= 4.0]
        anchor = liked if liked else ([cid for cid, r in ratings_dict.items() if r > 0][:3] or ["py_101"])

        content_vec_raw, _ = content_similarity_scores(self.courses_df, anchor)
        collab_scores, neighbors = user_user_scores(user_id, self.ratings, k_neighbors=k_neighbors)
        latent_user_row = latent_scores(self.ratings, n_components=latent_components, global_mean=self._global_mean)[user_id]
        pop = popularity_prior(self.ratings)

        content_n = min_max_norm(content_vec_raw)
        collab_n = min_max_norm(collab_scores)
        latent_n = min_max_norm(latent_user_row.copy())
        pop_n = min_max_norm(pop.copy())

        wsum = content_weight + collab_weight + latent_weight + popularity_weight
        if wsum <= 1e-9:
            raise ValueError("Hybrid weights must sum to a positive value")
        cw, uw, lw, pw = (
            content_weight / wsum,
            collab_weight / wsum,
            latent_weight / wsum,
            popularity_weight / wsum,
        )

        fused = cw * content_n + uw * collab_n + lw * latent_n + pw * pop_n
        fused_map = dict(zip(self._course_ids, fused.tolist()))

        weights = {"content": cw, "collab": uw, "latent": lw, "pop": pw}
        parts = {
            "content": dict(zip(self._course_ids, content_n.tolist())),
            "collab": dict(zip(self._course_ids, collab_n.tolist())),
            "latent": dict(zip(self._course_ids, latent_n.tolist())),
            "pop": dict(zip(self._course_ids, pop_n.tolist())),
        }

        candidates: list[str] = []
        for _, row in self.courses_df.iterrows():
            cid = row["course_id"]
            if constraints.prerequisite_strict and cid not in feasible:
                continue
            if not self._passes_hard_filters(row, constraints, ratings_dict):
                continue
            candidates.append(cid)

        reranked = maximal_marginal_relevance(sorted(set(candidates)), fused_map, self._item_similarity, mmr_lambda, top_n)

        rows: list[dict[str, Any]] = []
        for cid, mmr_score in reranked:
            idx = self._id_idx[cid]
            contrib = explain_breakdown(weights, parts, cid)
            rows.append(
                {
                    "course_id": cid,
                    "title": self.courses_df.iloc[idx]["title"],
                    "domain": self.courses_df.iloc[idx]["domain"],
                    "difficulty": int(self.courses_df.iloc[idx]["difficulty"]),
                    "duration_h": float(self.courses_df.iloc[idx]["duration_h"]),
                    "modality": self.courses_df.iloc[idx]["modality"],
                    "fused_rank_score": fused_map[cid],
                    "mmr_score": mmr_score,
                    "content_contribution": contrib["content"],
                    "collab_contribution": contrib["collab"],
                    "latent_contribution": contrib["latent"],
                    "popularity_contribution": contrib["pop"],
                }
            )

        diag = {
            "neighbor_accounts": [
                {
                    "user_id": int(v),
                    "similarity": float(sv),
                    "label": self.user_meta[v]["label"] if v < len(self.user_meta) else "",
                }
                for v, sv in neighbors
            ],
            "anchors": anchor,
            "candidate_pool": len(candidates),
            "feasible_pool": len(feasible),
            "global_mean_rating": self._global_mean,
            "normalized_weights": weights,
            "raw_signals": {
                cid: {
                    "content": float(content_n[self._id_idx[cid]]),
                    "collab": float(collab_n[self._id_idx[cid]]),
                    "latent": float(latent_n[self._id_idx[cid]]),
                    "pop": float(pop_n[self._id_idx[cid]]),
                }
                for cid in self._course_ids
            },
        }
        return pd.DataFrame(rows), diag

    def explain_recommendation(self, course_id: str, diag: dict[str, Any]) -> str:
        signals = diag["raw_signals"].get(course_id, {})
        w = diag["normalized_weights"]
        ranked = sorted(
            [
                ("content similarity to your top courses", w["content"] * signals.get("content", 0)),
                ("collaborative peers", w["collab"] * signals.get("collab", 0)),
                ("latent taste factors (SVD)", w["latent"] * signals.get("latent", 0)),
                ("catalog popularity", w["pop"] * signals.get("pop", 0)),
            ],
            key=lambda t: t[1],
            reverse=True,
        )
        lead, score = ranked[0]
        return f"Primary driver: {lead} (weighted contribution {score:.3f})."

    def signal_frame_for_user(self, user_id: int, latent_components: int = 8, k_neighbors: int = 5) -> pd.DataFrame:
        ratings_dict = self.user_rating_vector_dict(user_id)
        liked = [cid for cid, r in ratings_dict.items() if r >= 4.0]
        anchor = liked if liked else ([cid for cid, r in ratings_dict.items() if r > 0][:3] or ["py_101"])
        content_vec_raw, _ = content_similarity_scores(self.courses_df, anchor)
        collab_scores, _ = user_user_scores(user_id, self.ratings, k_neighbors=k_neighbors)
        latent_user_row = latent_scores(self.ratings, n_components=latent_components, global_mean=self._global_mean)[user_id]
        pop = popularity_prior(self.ratings)
        return pd.DataFrame(
            {
                "course_id": self._course_ids,
                "content_norm": min_max_norm(content_vec_raw),
                "collab_norm": min_max_norm(collab_scores),
                "latent_norm": min_max_norm(latent_user_row.copy()),
                "pop_norm": min_max_norm(pop.copy()),
            }
        )
