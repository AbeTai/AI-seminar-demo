from __future__ import annotations

import numpy as np
from typing import List, Tuple


def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    # Explicit dot for clarity
    return float(np.dot(a, b))


def pairwise_query_similarities(
    query_vec: np.ndarray, chunk_vecs: List[np.ndarray]
) -> List[Tuple[int, float]]:
    sims: List[Tuple[int, float]] = []
    for i, v in enumerate(chunk_vecs):
        sims.append((i, dot_product(query_vec, v)))
    sims.sort(key=lambda x: x[1], reverse=True)
    return sims

