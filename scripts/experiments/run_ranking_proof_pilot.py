"""Run the fixed ranking-proof fixtures and write a deterministic evidence receipt."""

import argparse
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import random

from verify_ranking_proof import Food, exhaustive_bounds, proof, verify


ROOT = Path(__file__).resolve().parents[2]
SEED = 20261215


def food(keys, rank, lo, hi):
    return Food(tuple(keys), rank, (Q(str(lo)), Q(str(hi))))


def boxes(**values):
    return {key: tuple(Q(str(x)) for x in interval) for key, interval in values.items()}


def named_fixtures(example):
    first, second = (food(example[key]["ingredients"], example[key]["selected_rank"], *example[key]["share_interval"])
                     for key in ("food_a", "food_b"))
    initial = boxes(**example["factors"])
    oat = Q(str(example["demo_observations"]["factor:oats"]))
    apple = Q(str(example["demo_observations"]["factor:apple"]))
    common_a = food(("common", "low"), 2, "1/2", "1/2")
    common_b = food(("common", "high"), 2, "1/2", "1/2")
    shared = boxes(common=(0, 100), low=(1, 1), high=(3, 3))
    repeated_a = food(("common", "common", "low"), 3, "1/4", "1/4")
    repeated_b = food(("common", "common", "high"), 3, "1/4", "1/4")
    two_a = food(("x", "y", "low"), 3, "1/3", "1/3")
    two_b = food(("x", "y", "high"), 3, "1/3", "1/3")
    one_a, one_b = food(("x",), 1, 1, 1), food(("y",), 1, 1, 1)
    return [
        ("demo_initial", first, second, initial, Q(0)),
        ("demo_oats_only", first, second, initial | {"oats": (oat, oat)}, Q(0)),
        ("demo_both_factors", first, second, initial | {"oats": (oat, oat), "apple": (apple, apple)}, Q(0)),
        ("shared_cancellation", common_a, common_b, shared, Q(0)),
        ("reverse_ranking", common_b, common_a, shared, Q(0)),
        ("repeated_keys", repeated_a, repeated_b, boxes(common=(0, 2), low=(1, 1), high=(9, 9)), Q(0)),
        ("two_shared_factors", two_a, two_b, boxes(x=(0, 3), y=(0, 3), low=(1, 1), high=(4, 4)), Q(0)),
        ("equal_emissions", one_a, one_a, boxes(x=(0, 4)), Q(0)),
        ("overlap", one_a, one_b, boxes(x=(1, 4), y=(3, 3)), Q(0)),
        ("band_boundary", food(("x", "y", "z"), 2, "0.15", "0.25"), food(("rice",), 1, 1, 1),
         boxes(x=(2, 2), y=(5, 5), z=(8, 8), rice=(5, 5)), Q(0)),
        ("equal_to_positive_margin", one_a, one_b, boxes(x=(1, 1), y=("1.001", "1.001")), Q(1, 1000)),
    ]


def random_fixtures():
    generator = random.Random(SEED)
    keys = ("w", "x", "y", "z")

    def choose_food():
        n = generator.randint(1, 4)
        ingredients = tuple(generator.choice(keys) for _ in range(n))
        rank = generator.randint(1, n)
        low, high = (Q(1, n) if rank == 1 else Q(0)), Q(1, rank)
        x, y = sorted(generator.choices(range(5), k=2))
        return Food(ingredients, rank, (low + x * (high - low) / 4, low + y * (high - low) / 4))

    for i in range(1, 65):
        first, second = choose_food(), choose_food()
        intervals = {}
        for key in sorted(set(first.keys + second.keys)):
            low = Q(generator.randrange(0, 15), 4)
            intervals[key] = low, low + Q(generator.randrange(0, 9), 4)
        yield f"random_{i:02d}", first, second, intervals, Q(0)


def record(name, first, second, intervals, margin):
    low, high = exhaustive_bounds(first, second, intervals)
    expected = "A<B" if high < -margin else "B<A" if low > margin else None
    receipt = proof(first, second, intervals, margin)
    actual = receipt["direction"] if receipt else None
    assert actual == expected, (name, expected, actual)
    shared = sum(intervals[key][0] < intervals[key][1] for key in set(first.keys) & set(second.keys))
    row = {"name": name, "oracle_bounds": [str(low), str(high)], "direction": actual,
           "margin": str(margin), "full_shared_corner_leaves": 2**shared,
           "input": {"A": [first.keys, first.rank, list(map(str, first.band))],
                     "B": [second.keys, second.rank, list(map(str, second.band))],
                     "factor_boxes": {key: list(map(str, pair)) for key, pair in intervals.items()}}}
    if receipt:
        encoded = json.dumps(receipt, separators=(",", ":"))
        upper, nodes, leaves = verify(first, second, intervals, json.loads(encoded), margin)
        directed_oracle = high if actual == "A<B" else -low
        assert directed_oracle <= upper < -margin and leaves <= 2**shared
        row.update(proof=receipt, proof_upper=str(upper), proof_bytes=len(encoded.encode()), nodes=nodes, leaves=leaves)
    return row


def rejection_checks(cases):
    _, first, second, intervals, margin = next(row for row in cases if row[0] == "shared_cancellation")
    good = proof(first, second, intervals, margin)
    missing = deepcopy(good)
    missing["tree"].pop("high")
    false_line = deepcopy(good)
    false_line["tree"]["low"]["lines"][0][0] = "-1000"
    wrong_direction = deepcopy(good)
    wrong_direction["direction"] = "B<A"
    assert proof(first, second, intervals, max_nodes=1) is None
    checks = {
        "missing_branch": lambda: verify(first, second, intervals, missing),
        "false_affine_line": lambda: verify(first, second, intervals, false_line),
        "wrong_direction": lambda: verify(first, second, intervals, wrong_direction),
        "changed_input": lambda: verify(first, second, intervals | {"high": (Q(0), Q(0))}, good),
        "strict_margin": lambda: verify(first, second, intervals, good, margin=Q(1)),
        "infeasible_share_band": lambda: food(("common", "low"), 2, "0.7", "0.8"),
    }
    rejected = {}
    for name, attempt in checks.items():
        try:
            attempt()
        except ValueError as exc:
            rejected[name] = str(exc)
        else:
            raise AssertionError(f"Invalid proof or input accepted: {name}")
    return rejected | {"node_cap": "Proof withheld at cap of one node"}


def production_crosscheck(rows):
    from food_carbon_cert.certification import Decision, FoodUncertainty, certify_pair
    from food_carbon_cert.uncertainty import FactorInterval

    labels = {Decision.A_LOWER: "A<B", Decision.B_LOWER: "B<A", Decision.ABSTAIN: None}
    checks = []
    for row in rows:
        inputs = row["input"]
        foods = [FoodUncertainty(keys, rank, *(float(Q(s)) for s in band), clip_interval=True)
                 for keys, rank, band in (inputs["A"], inputs["B"])]
        factors = {key: FactorInterval(*(float(Q(s)) for s in pair)) for key, pair in inputs["factor_boxes"].items()}
        result = certify_pair(*foods, factors, tolerance=float(Q(row["margin"])))
        low, high = (float(Q(s)) for s in row["oracle_bounds"])
        error = max(abs(low - result.lower_bound), abs(high - result.upper_bound))
        near_boundary = min(abs(low - result.tolerance), abs(high + result.tolerance)) <= 1e-10
        actual = labels[result.decision]
        assert error <= 1e-10 and (actual == row["direction"] or near_boundary), row["name"]
        checks.append({"name": row["name"], "bound_error": error, "oracle_direction": row["direction"],
                       "production_direction": actual, "near_boundary": near_boundary})
    return {"cases": len(checks), "maximum_absolute_bound_error": max(row["bound_error"] for row in checks),
            "direction_disagreements": [row for row in checks if row["oracle_direction"] != row["production_direction"]],
            "rows": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--production-receipt", type=Path, help="Also call the existing oracle using the project environment")
    args = parser.parse_args()
    example_path = ROOT / "app/assets/example.json"
    example = example_path.read_bytes()
    cases = named_fixtures(json.loads(example)) + list(random_fixtures())
    rows = [record(*case) for case in cases]
    certified = [row for row in rows if row["direction"] is not None]
    result = {"seed": SEED, "example_sha256": sha256(example).hexdigest(), "cases": len(rows),
              "certified": len(certified), "withheld": len(rows) - len(certified),
              "proof_leaves": sum(row["leaves"] for row in certified),
              "full_shared_corner_leaves_for_certified_cases": sum(row["full_shared_corner_leaves"] for row in certified),
              "rejection_checks": rejection_checks(cases), "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps({name: value for name, value in result.items() if name != "rows"}, indent=2))
    if args.production_receipt:
        crosscheck = production_crosscheck(rows)
        args.production_receipt.parent.mkdir(parents=True, exist_ok=True)
        args.production_receipt.write_bytes((json.dumps(crosscheck, indent=2) + "\n").encode())
        print(json.dumps({name: value for name, value in crosscheck.items() if name != "rows"}, indent=2))


if __name__ == "__main__":
    main()
