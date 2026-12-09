"""Deterministic in-fold SMOTE because imbalanced-learn is unavailable; PDF permits own.

Only called on transformed training-fold rows inside CV/final training; never val/test.
"""
from __future__ import annotations

import numpy as np


def smote_oversample(X: np.ndarray, y: np.ndarray, *, random_state: int = 42, k_neighbors: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """SMOTE minority oversampling to majority count; synthetic points only train fold."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int).ravel()
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("X 2D + y length match required")
    if len(X) == 0 or not np.isfinite(X).all():
        raise ValueError("finite nonempty X required")
    classes, counts = np.unique(y, return_counts=True)
    if set(classes.tolist()) != {0, 1}:
        return X.copy(), y.copy()
    minority_label = int(classes[np.argmin(counts)])
    majority_count = int(max(counts))
    minority_count = int(min(counts))
    n_to_generate = majority_count - minority_count
    if n_to_generate <= 0 or minority_count < 2:
        return X.copy(), y.copy()
    X_minority = X[y == minority_label]
    k = min(k_neighbors, minority_count - 1)
    rng = np.random.default_rng(random_state)
    # Deterministic k-nearest-neighbor search in transformed numeric space.
    # k+1 includes self; only k other neighbors considered.
    generated = []
    for _ in range(n_to_generate):
        i = int(rng.integers(0, len(X_minority)))
        sample = X_minority[i]
        distances = np.sum((X_minority - sample) ** 2, axis=1)
        distances[i] = np.inf
        nearest = np.argsort(distances, kind="stable")[:k]
        if len(nearest) == 0:
            continue
        neighbor = X_minority[int(nearest[int(rng.integers(0, len(nearest)))])]
        gap = float(rng.random())
        generated.append(sample + gap * (neighbor - sample))
    if generated:
        X_out = np.vstack([X, np.asarray(generated)])
        y_out = np.concatenate([y, np.full(len(generated), minority_label, dtype=int)])
    else:
        X_out, y_out = X.copy(), y.copy()
    return X_out, y_out
