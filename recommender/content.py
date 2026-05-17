from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_tfidf_matrix(texts: list[str]):
    vect = TfidfVectorizer(stop_words="english", min_df=1)
    matrix = vect.fit_transform(texts)
    return vect, matrix


def content_similarity_scores(
    courses_df: pd.DataFrame,
    seed_course_ids: list[str],
    *,
    keyword_col: str = "keywords",
) -> tuple[np.ndarray, np.ndarray]:
    vect, cm = build_tfidf_matrix(courses_df[keyword_col].tolist())
    id_to_row = dict(zip(courses_df["course_id"], range(len(courses_df))))
    idxs = [id_to_row[c] for c in seed_course_ids if c in id_to_row]
    if not idxs:
        return np.zeros(len(courses_df)), np.asarray([])
    centroid = np.asarray(cm[idxs].mean(axis=0))
    sim = cosine_similarity(centroid, cm).ravel().astype(np.float64)
    dense = centroid.toarray().ravel() if hasattr(centroid, "toarray") else np.asarray(centroid).ravel()
    return sim, dense
