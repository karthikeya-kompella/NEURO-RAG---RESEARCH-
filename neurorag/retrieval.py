"""Case retrieval by cosine similarity on standardised feature vectors.

v1 compared raw vectors, so a few large-valued features (e.g. the theta/alpha
ratio) dominated the cosine and the tiny absolute band powers were ignored.
Here every feature is z-scored with statistics from the case base only, and
the query recording itself is always excluded.
"""
from collections import Counter

import numpy as np


class Retriever:
    def __init__(self, cases: list[dict]):
        self.cases = cases
        X = np.array([c["vector"] for c in cases], dtype=float)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-9
        Z = (X - self.mean) / self.std
        self.Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)

    def _embed(self, vector) -> np.ndarray:
        z = (np.asarray(vector, dtype=float) - self.mean) / self.std
        return z / (np.linalg.norm(z) + 1e-12)

    def search(self, vector, k: int = 5, exclude_path: str | None = None) -> list[tuple[float, dict]]:
        sims = self.Z @ self._embed(vector)
        order = np.argsort(-sims)
        hits = []
        for i in order:
            if exclude_path is not None and self.cases[i]["file_path"] == exclude_path:
                continue
            hits.append((float(sims[i]), self.cases[i]))
            if len(hits) == k:
                break
        return hits


def majority_condition(hits: list[tuple[float, dict]]) -> str:
    """Majority vote; ties broken by the summed similarity of each condition."""
    votes = Counter(c["condition"] for _, c in hits)
    weight = Counter()
    for sim, c in hits:
        weight[c["condition"]] += sim
    return max(votes, key=lambda cond: (votes[cond], weight[cond]))
