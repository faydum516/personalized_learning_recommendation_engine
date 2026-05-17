from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD


def latent_scores(
    ratings_matrix: np.ndarray,
    n_components: int = 6,
    global_mean: float | None = None,
) -> np.ndarray:
    r = ratings_matrix.astype(np.float64)
    observed = r[r > 0]
    mu = float(np.mean(observed)) if global_mean is None else global_mean
    filled = np.where(r > 0, r - mu, 0.0)
    mask = r > 0
    weighted = filled * mask
    n_users, n_items = weighted.shape
    k = min(n_components, n_items - 1, n_users - 1)
    if k < 1:
        return np.clip(r, 1.0, 5.0)
    svd = TruncatedSVD(n_components=k, random_state=0)
    u = svd.fit_transform(weighted)
    vt = svd.components_
    recon = u @ vt + mu
    return np.clip(recon, 1.0, 5.0)
