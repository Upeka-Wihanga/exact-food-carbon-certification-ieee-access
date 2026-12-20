"""Ordered compositions with several rank intervals."""

from functools import lru_cache
from itertools import combinations

import numpy as np


@lru_cache(maxsize=None)
def systems(n, ranks):
    """List nonsingular systems for vertices in ordered-simplex coordinates."""
    # z_i = s_i - s_(i+1). Then s_r = sum(z_i, i >= r), and sum(i*z_i) = 1.
    positions = np.arange(1, n + 1)
    out = []
    for k in range(1, min(n, len(ranks) + 1) + 1):
        for active in combinations(range(len(ranks)), k - 1):
            indices = np.array(list(combinations(range(n), k)))
            axes = positions[indices]
            matrix = np.stack([axes, *(axes >= ranks[i] for i in active)], axis=1).astype(float)
            valid = np.abs(np.linalg.det(matrix)) > .5
            out.append((active, indices[valid], np.linalg.inv(matrix[valid])))
    return out


def rounded_polytope_vertices(ingredient_count, constraints):
    """Enumerate feasible vertices when one or more ranks have interval bounds."""
    n = ingredient_count
    ranks = tuple(rank for rank, _, _ in constraints)
    lower = np.array([float(lo) for _, lo, _ in constraints])
    upper = np.array([float(hi) for _, _, hi in constraints])
    results = []
    for active, indices, inverses in systems(n, ranks):
        bounds = [[]]
        for i in active:
            bounds = [row + [value] for row in bounds for value in sorted({lower[i], upper[i]})]
        rhs = np.array([[1, *row] for row in bounds])
        for vector in rhs:
            differences = inverses @ vector
            candidates = np.zeros((len(indices), n))
            np.put_along_axis(candidates, indices, differences, axis=1)
            shares = np.cumsum(candidates[:, ::-1], axis=1)[:, ::-1]
            observed = shares[:, np.array(ranks, dtype=int) - 1]
            legal = ((differences >= -2e-13).all(axis=1)
                     & (observed >= lower - 2e-13).all(axis=1)
                     & (observed <= upper + 2e-13).all(axis=1))
            if legal.any():
                results.append(shares[legal])
    if not results:
        raise ValueError("infeasible rounded rank constraints")
    return np.unique(np.round(np.concatenate(results), decimals=14), axis=0)
