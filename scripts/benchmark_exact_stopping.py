"""Compare screening with exact scoring that stops on zero modeled value."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "stage26"))
import benchmark_screened_policy as bench
from audit_fcid_two_query import dump
from fcid_coverage_confirmation import conditional_value, normalized_observation, recipe_shares
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import PolicyComputationCache, available_actions, state_value
from food_carbon_cert.stage26.preflight import generate_factor_world
from matched_scoring_benchmark import ordered_actions, share_law
from two_query_reference import Reference


TIE = 1e-12


def run_exact_stop(initial, scenarios):
    start = perf_counter()
    cache = PolicyComputationCache()
    first_best = None
    reference = None
    if not state_value(initial, cache).certified:
        actions = ordered_actions(initial)
        if actions:
            reference = Reference(initial, actions, share_law(initial, .5))
            values = [bench.Continuations(reference, a).exact() for a in actions]
            if max(values) > TIE:
                first_best = actions[bench.first_best(values)]

    def decide(state, first, observed):
        if first is None:
            return first_best
        actions = ordered_actions(state)
        if not actions:
            return None
        coordinate = normalized_observation(initial, first, observed)
        values = [conditional_value(reference, first, coordinate, a) for a in actions]
        return actions[bench.first_best(values)] if max(values) > TIE else None

    records = [bench.execute(initial, obs, truth, cache, decide) for obs, truth in scenarios]
    return records, perf_counter() - start


def summarize(rows):
    data = {m: np.array([row[m] for row in rows]) for m in ("screened", "exact_stop")}
    delta = data["screened"] - data["exact_stop"]
    categories = sorted({r["category"] for r in rows})
    groups = [[i for i, r in enumerate(rows) if r["category"] == key] for key in categories]
    rng = np.random.default_rng(bench.BOOTSTRAP_SEED)
    cls = rng.integers(len(groups), size=(5000, len(groups)))
    worlds = rng.integers(len(bench.SEEDS), size=(5000, len(bench.SEEDS)))
    group_sums = np.array([delta[group].sum(axis=0) for group in groups])
    sampled = group_sums[cls].sum(axis=1)
    draws = sampled[np.arange(len(cls))[:, None], worlds].mean(axis=1)
    draws /= np.array([len(group) for group in groups])[cls].sum(axis=1)[:, None]
    interval = np.quantile(draws * [100, 1], [.025, .975], axis=0)
    return {
        "coverage_pct": {m: float(100 * a[:, :, 0].mean()) for m, a in data.items()},
        "mean_queries": {m: float(a[:, :, 1].mean()) for m, a in data.items()},
        "total_seconds": {m: sum(r["seconds"][m] for r in rows) for m in data},
        "median_ms_per_pair": {m: 1000 * median(r["seconds"][m] for r in rows) for m in data},
        "delta_coverage_pp": float(100 * delta[:, :, 0].mean()),
        "coverage_paired_95_ci_pp": interval[:, 0].tolist(),
        "delta_queries": float(delta[:, :, 1].mean()),
        "queries_paired_95_ci": interval[:, 1].tolist(),
        "discordant_certificates": [int(np.count_nonzero(delta[:, :, 0] == sign)) for sign in (1, -1)],
    }


def run(primary, output):
    import json

    registry, cases = bench.design()
    design_file = primary / "design.json"
    if json.loads(json.dumps(registry)) != json.loads(design_file.read_text(encoding="utf-8")):
        raise ValueError("code or cases differ from main registration")
    if output.exists():
        raise FileExistsError(output)
    shares = recipe_shares(cases)
    intervals = {key: bounds for _, _, state in cases for key, bounds in state.factor_intervals.items()}
    worlds = [generate_factor_world(intervals, seed) for seed in bench.SEEDS]
    rows = []
    for i, (_, category, initial) in enumerate(cases):
        a, b = initial.food_a.recipe_id, initial.food_b.recipe_id
        scenarios = list(bench.observations(initial, shares[a], shares[b], worlds))

        def screened():
            details, _ = bench.run_method("screened", initial, scenarios)
            return details["records"], details["elapsed_seconds"]

        methods = (("screened", screened), ("exact_stop", lambda: run_exact_stop(initial, scenarios)))
        values = {name: method() for name, method in (methods if i % 2 == 0 else methods[::-1])}
        rows.append({"pair": [a, b], "category": category, "screened": values["screened"][0],
                     "exact_stop": values["exact_stop"][0],
                     "seconds": {name: item[1] for name, item in values.items()}})
        if (i + 1) % 48 == 0:
            print(f"Sensitivity: {i + 1}/{len(cases)} pairs completed", flush=True)
    result = summarize(rows)
    dump(output, {"status": "post-primary sensitivity on the same FCID holdout",
                  "stopping_rule": "abstain when all legal options have modeled value at most 1e-12",
                  "primary_design_sha256": sha256_file(design_file),
                  "code_sha256": sha256_file(Path(__file__)), "summary": result, "outcomes": rows})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.primary, args.output)
