"""Exhaustively check the static-order theorem on finite rational scoring laws."""

from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/stage26"))
from additive_factor_acquisition import near_additive_bounds, optimal_factor_set, uniform_factor_score
from three_query_envelope import ThreeQueryScorer


def finite_checks():
    generator = Random(20261216)
    laws = (((Q(-1), Q(1, 2)), (Q(1), Q(1, 2))),
            ((Q(-1), Q(1, 10)), (Q(-1, 4), Q(2, 10)), (Q(1, 2), Q(3, 10)), (Q(1), Q(4, 10))))
    checked = 0
    for law in laws:
        for _ in range(24):
            widths = tuple(Q(generator.randrange(0, 8), 2) for _ in range(generator.randrange(3, 7)))
            center = Q(generator.randrange(-16, 17), 2)
            residual = center-Q(generator.randrange(4), 2), center+Q(generator.randrange(4), 2)
            margin = Q(generator.randrange(3), 2)

            def certifies(total, unseen):
                return residual[1]+total+unseen < -margin or residual[0]+total-unseen > margin

            @cache
            def optimal(mask, subtotal, budget):
                remaining = tuple(i for i in range(len(widths)) if mask & (1 << i))
                if certifies(subtotal, sum(widths[i] for i in remaining)):
                    return Q(1)
                if budget == 0 or not remaining:
                    return Q(0)
                return max(sum(weight*optimal(mask ^ (1 << i), subtotal+widths[i]*value, budget-1)
                               for value, weight in law) for i in remaining)

            @cache
            def fixed(selection):
                unseen = sum(widths) - sum(widths[i] for i in selection)
                return sum(prod(row[1] for row in replies)
                           for replies in product(law, repeat=len(selection))
                           if certifies(sum(widths[i]*row[0] for i, row in zip(selection, replies, strict=True)), unseen))

            all_mask = (1 << len(widths)) - 1
            for budget in range(len(widths)+1):
                plan = optimal_factor_set(widths, budget)
                assert fixed(tuple(sorted(plan))) == optimal(all_mask, Q(0), budget)
                checked += 1
                if budget:
                    for first, width in enumerate(widths):
                        forced = sum(p*optimal(all_mask ^ (1 << first), width*u, budget-1) for u, p in law)
                        assert fixed(tuple(sorted(optimal_factor_set(widths, budget, first=first)))) == forced
                        checked += 1
    return checked


def knapsack_recipe():
    weights = (1, 2, 3)
    threshold = Q(3, 2)
    total = sum(weights)
    nom = Q(1, len(weights)+1)
    keys = [f"x{i}" for i in range(len(weights))]
    factors = {key: (0, (len(weights)+1)*weight) for key, weight in zip(keys, weights, strict=True)}
    factors |= {"offset": ((len(weights)+1)*total,)*2, "hi": (2*total,)*2,
                "lo": (2*threshold,)*2, "zero": (0, 0)}
    record = {"factor_intervals": factors, "observed_factor_keys": [],
              "food_a": {"factor_keys": ["offset", *keys], "selected_rank": len(weights)+1,
                         "share_bounds": [nom, nom], "share_observed": True},
              "food_b": {"factor_keys": ["hi", "lo", "zero"], "selected_rank": 3,
                         "share_bounds": [0, 0], "share_observed": True}}
    model = ThreeQueryScorer(record, margin=0)
    available = model.eligible((), (None, None))
    assert len(available) == 3 and all(kind == "factor" for kind, _ in available)
    result = (Q(13, 144),)*2
    assert all(model.score(action)[:2] == result for action in available)
    print("Legal recipe knapsack-volume fixture: 13/144 under every first action.")


if __name__ == "__main__":
    count = finite_checks()
    assert uniform_factor_score((1, 1, 1), (0, 0), (0, 1), Q(0)) == Q(1, 4)
    assert near_additive_bounds((2, 1), (0, 0), Q(1, 4), 1, Q(0)) == (Q(3, 8), Q(5, 8))
    print(f"Checked {count} optimal values against exhaustive rational adaptive trees.")
    print("Verified exact uniform scores and near-additive bounds.")
    knapsack_recipe()
