"""Independently enclose each first-action score on a rectangular partition."""

from argparse import ArgumentParser
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_fcid_two_query import MARGIN, TOLERANCE, dump, eligible_states, share_atoms
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import ActionKind, FoodSide


@lru_cache(maxsize=128)
def ranked_rows(size, rank, lower, upper):
    """Build compositions independently in rational ordered-increment coordinates."""
    coefficients = [Fraction(1, k) if k >= rank else Fraction(0)
                    for k in range(1, size + 1)]
    lo = max(min(coefficients), Fraction(str(lower)))
    hi = min(max(coefficients), Fraction(str(upper)))
    if lo > hi:
        if float(lo) != float(hi):
            raise ValueError("unattainable independent rank slice")
        lo = hi = min(max(Fraction(str(lower)), min(coefficients)), max(coefficients))
    points = set()
    for k, value in enumerate(coefficients, 1):
        if lo <= value <= hi:
            points.add(tuple(Fraction(1, k) if i < k else 0 for i in range(size)))
    for i, j in combinations(range(size), 2):
        a, b = coefficients[i], coefficients[j]
        for target in {lo, hi}:
            if not min(a, b) < target < max(a, b):
                continue
            t = (target - a) / (b - a)
            points.add(tuple(
                ((1 - t) / (i + 1) if k <= i else 0)
                + (t / (j + 1) if k <= j else 0) for k in range(size)
            ))
    if not points:
        raise ValueError("independent rank slice has no vertices")
    return np.asarray(sorted(points), dtype=float)


class CellAudit:
    def __init__(self, state, actions, atoms, size):
        self.state = state
        self.actions = actions
        self.atoms = atoms
        self.size = size
        self.keys = tuple(state.factor_intervals)
        self.lo = np.array([state.factor_intervals[k].lower for k in self.keys])
        self.hi = np.array([state.factor_intervals[k].upper for k in self.keys])
        self.geometries = {}
        self.events = {}

    def coefficients(self, share_a, share_b):
        key = share_a, share_b
        if key not in self.geometries:
            foods = []
            for food, share in zip((self.state.food_a, self.state.food_b), key):
                low, high = ((food.share_interval.lower, food.share_interval.upper)
                             if share is None else (share, share))
                ranks = ranked_rows(len(food.factor_keys), food.selected_rank, low, high)
                transform = np.equal.outer(food.factor_keys, self.keys)
                foods.append(ranks @ transform)
            a, b = foods
            self.geometries[key] = np.repeat(a, len(b), axis=0) - np.tile(b, (len(a), 1))
        return self.geometries[key]

    def event(self, *observations):
        a, b = None, None
        indexes = []
        for action, value in observations:
            if action.kind is ActionKind.FACTOR:
                indexes.append(self.keys.index(action.acquisition.factor_key))
            elif action.acquisition.side is FoodSide.A:
                a = value
            else:
                b = value
        key = tuple(indexes), a, b
        if key in self.events:
            return self.events[key]
        shape = (self.size,) * len(indexes)
        certain = np.zeros(shape, dtype=bool)
        possible = certain.copy()
        observed = np.asarray(indexes, dtype=int)
        uncertain = np.array([k for k in range(len(self.keys)) if k not in indexes],
                             dtype=int)
        coeff = self.coefficients(a, b)
        for direction in (-1, 1):
            signed = direction * coeff
            unobserved = signed[:, uncertain]
            fixed = (np.maximum(unobserved, 0) @ self.hi[uncertain]
                     + np.minimum(unobserved, 0) @ self.lo[uncertain])
            reveal_coeff = signed[:, observed]
            fixed += reveal_coeff @ self.lo[observed] + MARGIN
            normalized = reveal_coeff * (self.hi[observed] - self.lo[observed])
            if np.any(fixed + np.minimum(normalized, 0).sum(axis=1) >= 2e-14):
                continue
            active = fixed + np.maximum(normalized, 0).sum(axis=1) >= -2e-14
            guarantee = np.ones(shape, dtype=bool)
            admissible = guarantee.copy()
            left = np.arange(self.size) / self.size
            for start in range(0, int(active.sum()), 64):
                weights = normalized[active][start:start + 64]
                constants = fixed[active][start:start + 64]
                if not indexes:
                    guarantee &= bool(np.all(constants < -2e-14))
                    admissible &= bool(np.all(constants < 2e-14))
                    continue
                high = constants.copy()
                low = constants.copy()
                for axis in range(len(indexes)):
                    offset_shape = [1] * len(indexes) + [len(constants)]
                    offset_shape[axis] = self.size
                    delta = (left[:, None] * weights[:, axis]).reshape(offset_shape)
                    high = high + delta + np.maximum(weights[:, axis], 0) / self.size
                    low = low + delta + np.minimum(weights[:, axis], 0) / self.size
                guarantee &= np.all(high < -2e-14, axis=-1)
                admissible &= np.all(low < 2e-14, axis=-1)
            certain |= guarantee
            possible |= admissible
        self.events[key] = certain, possible
        return certain, possible

    def score(self, first):
        rest = [second for second in self.actions if second != first]
        outcomes = ((None, 1.),) if first.kind is ActionKind.FACTOR else (
            self.atoms[first.acquisition.side])
        total = np.zeros(2)
        for value, weight in outcomes:
            initial = (first, value)
            best = tuple(np.asarray(x, dtype=float) for x in self.event(initial))
            for second in rest:
                if second.kind is ActionKind.FACTOR:
                    next_value = tuple(x.mean(axis=-1)
                                       for x in self.event(initial, (second, None)))
                else:
                    next_value = [0., 0.]
                    for atom, prob in self.atoms[second.acquisition.side]:
                        for i, indicator in enumerate(self.event(initial, (second, atom))):
                            next_value[i] = next_value[i] + prob * indicator
                best = tuple(np.maximum(a, b) for a, b in zip(best, next_value))
            total += weight * np.array([x.mean() for x in best])
        return list(map(float, total))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    started = perf_counter()
    source = json.loads(args.scores.read_text(encoding="utf-8"))
    states, _, _ = eligible_states()
    checked = {}
    for pair in source["pairs"]:
        state, actions = states[pair["pair_id"]]
        audit = CellAudit(state, actions, share_atoms(state), 64)
        pair_checks = {}
        for action, score in zip(actions, pair["scores"], strict=True):
            if action.action_id != score["action_id"]:
                raise ValueError("action identity mismatch")
            lower, upper = audit.score(action)
            if not lower - TOLERANCE <= score["reference"] <= upper + TOLERANCE:
                raise AssertionError((pair["pair_id"], action.action_id, lower, upper, score))
            pair_checks[action.action_id] = [lower, upper]
        checked[pair["pair_id"]] = pair_checks
        print(f"Independent geometry and cells verified pair {pair['pair_id']}", flush=True)
    dump(args.output, {"source_scores_sha256": sha256_file(args.scores),
                       "code_sha256": sha256_file(Path(__file__)),
                       "runtime_seconds": perf_counter() - started,
                       "checks": checked})


if __name__ == "__main__":
    main()
