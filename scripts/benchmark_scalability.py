"""Controlled candidate-count comparison under matched stopping and tie rules."""

from argparse import ArgumentParser
from itertools import chain
import json
from pathlib import Path

import numpy as np

import benchmark_matched_stopping as methods
from food_carbon_cert.disclosure import ShareInterval
from food_carbon_cert.stage26 import Stage26FoodState, Stage26PairState
from food_carbon_cert.uncertainty import FactorInterval


COUNTS = (4, 8, 12, 16, 24)
PAIRS = 8
WORLDS = 16
SEED = 30112


def instances():
    generator = np.random.default_rng(SEED)
    for count in COUNTS:
        ingredients = (count - 2) // 2
        for case in range(PAIRS):
            keys = [tuple(f"{side}{i}" for i in range(ingredients)) + (f"{side}fixed",)
                    for side in ("A", "B")]
            factors = {}
            for key in chain.from_iterable(keys):
                center = generator.uniform(2, 5)
                width = 0 if key.endswith("fixed") else generator.uniform(.8, 1.6)
                factors[key] = FactorInterval(center - width, center + width)
            foods = [Stage26FoodState(f"{side} {count} {case}", group, 1, ShareInterval(.55, .75))
                     for side, group in zip(("A", "B"), keys, strict=True)]
            state = Stage26PairState(*foods, factors, frozenset(), 2)
            scenarios = []
            for _ in range(WORLDS):
                world = {key: float(generator.uniform(box.lower, box.upper))
                         for key, box in factors.items()}
                shares = tuple(float(generator.uniform(.55, .75)) for _ in foods)
                composition = [(share, *((1-share)/ingredients for _ in range(ingredients)))
                               for share in shares]
                scenarios.extend(methods.bench.observations(state, *composition, [world]))
            if len(methods.common.ordered_actions(state)) != count:
                raise AssertionError("unexpected candidate count")
            yield count, case, state, scenarios


def protocol():
    sources = (Path(__file__), Path(methods.__file__))
    return {"candidate_counts": COUNTS, "cases_per_count": PAIRS, "worlds_per_case": WORLDS,
            "seed": SEED, "scope": "synthetic controlled stress test with simulated factors",
            "comparison": "direct exact versus strip screening, identical stopping and ties",
            "code_sha256": {path.name: methods.common.sha256_file(path) for path in sources}}


def run(output, design):
    rows = []
    policies = ("exact", "strip_screen")
    for count, index, state, scenarios in instances():
        order = policies if index % 2 == 0 else policies[::-1]
        results = {name: methods.run_policy(state, scenarios, name) for name in order}
        exact, screened = (results[name] for name in policies)
        if exact["first"] != screened["first"] or exact["traces"] != screened["traces"]:
            raise AssertionError(f"decision changed at {count} candidates, instance {index}")
        rows.append({"candidates": count, "case": index, "results": results})
    summaries = []
    for count in COUNTS:
        group = [row["results"] for row in rows if row["candidates"] == count]
        subset = [r for r in group if r["exact"]["work"]["integrated"]]
        seconds = {name: sum(r[name]["elapsed_seconds"] for r in group) for name in policies}
        integrated = {name: sum(r[name]["work"]["integrated"] for r in group) for name in policies}
        summaries.append({"candidates": count, "initially_unresolved_cases": len(subset),
                          "seconds": seconds, "integrations": integrated,
                          "runtime_reduction_pct": 100*(1-seconds["strip_screen"]/seconds["exact"])})
    report = {"design": design, "matched_traces": True, "trials": len(rows)*WORLDS,
              "by_candidate_count": summaries, "outcomes": rows}
    methods.common.dump(output / "result.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "outcomes"}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    design = protocol()
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        methods.common.dump(receipt, design)
    elif json.loads(receipt.read_text(encoding="utf-8")) != json.loads(json.dumps(design)):
        raise ValueError("scalability design or code changed")
    else:
        run(args.output, design)
