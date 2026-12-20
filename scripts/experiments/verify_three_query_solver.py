"""Known answers and an independent replay of the irrational-switch witness."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/stage26"))

from three_query_envelope import ThreeQueryScorer
from verify_three_query_switch import SHARES


def food(keys, rank, band, observed=True):
    return {"factor_keys": keys, "selected_rank": rank, "share_bounds": band, "share_observed": observed}


def check_fixed_recipes(size, comparison, expected):
    keys = [f"factor_{i}" for i in range(size)]
    share = str(Q(1, size))
    state = {"food_a": food(keys, size, [share, share]), "food_b": food(["X"], 1, [1, 1]),
             "observed_factor_keys": [], "factor_intervals": {**dict.fromkeys(keys, [0, 1]), "X": [comparison]*2}}
    scorer = ThreeQueryScorer(state, margin=0)
    actions = scorer.eligible((), (None, None))
    assert len(actions) == size
    assert all(scorer.score(action)[:2] == (expected, expected) for action in actions)
    print(f"{size} independent factors, threshold {comparison}: {expected} for every first action")


def check_irrational_case(crosscheck):
    state = {"food_a": food(["Y", "Z"], 1, ["1/2", "7/8"], observed=False),
             "food_b": food(["X"], 1, [1, 1]), "observed_factor_keys": [],
             "factor_intervals": {"X": ["99/20", "497/100"], "Y": [3, 5], "Z": [4, 14]}}
    scorer = ThreeQueryScorer(state, margin=0, atoms=(tuple((t, Q(1, 2)) for t in SHARES), ()))
    lo, hi, roots, _ = scorer.score(("factor", scorer.factor_keys.index("X")))
    # Compare the enclosure with the exact radical by rational square comparisons.
    rational_part, radical_coefficient = Q(139351013621, 311904600000), Q(365, 148526)
    assert 0 < (lo-rational_part)/radical_coefficient < (hi-rational_part)/radical_coefficient
    assert ((lo-rational_part)/radical_coefficient)**2 < 3066 < ((hi-rational_part)/radical_coefficient)**2
    assert roots == 1 and 0 < hi-lo < Q("1e-18")
    print(f"Irrational X-first score {float(lo):.13f} enclosed to width {float(hi-lo):.3g}")
    broader = state | {"factor_intervals": state["factor_intervals"] | {"X": [4, 7]}}
    scorer = ThreeQueryScorer(broader, margin=0, atoms=(tuple((t, Q(1, 2)) for t in SHARES), ()))
    bounds = {scorer.action_id(action): scorer.score(action)[:2]
              for action in scorer.eligible((), (None, None))}
    fallback = max(hi for key, (_, hi) in bounds.items() if key != "factor:X")
    assert bounds["factor:X"][0]-fallback > Q("0.013")
    print("X uniquely optimal for the wider uniform X law:")
    for key, (lo, hi) in bounds.items():
        print(f"  {key:9} {float(lo):.12f} (enclosure width {float(hi-lo):.3g})")
    if crosscheck:
        from run_three_query_benchmark import nested_reference

        record = broader | {
            "food_a": broader["food_a"] | {"recipe_id": "A", "share_bounds": ["0.5", "0.875"]},
            "food_b": broader["food_b"] | {"recipe_id": "B"},
            "budget": 3,
            "spent": 0,
            "margin": 0,
            "atoms": {"A": [(0.5, 0.5), (0.875, 0.5)]},
        }
        for key, (lo, hi) in bounds.items():
            independently = nested_reference(record, key)
            assert not independently["warnings"]
            assert abs(independently["coarse"]-independently["fine"]) <= 2e-7
            assert float(lo)-2e-7 <= independently["fine"] <= float(hi)+2e-7
            print(f"  nested {key:9} {independently['fine']:.12f}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--crosscheck", action="store_true")
    args = parser.parse_args()
    check_fixed_recipes(4, "2", Q(1))
    check_fixed_recipes(8, "0.5", Q(0))
    check_fixed_recipes(4, "0.5", Q(1, 3))
    check_irrational_case(args.crosscheck)
