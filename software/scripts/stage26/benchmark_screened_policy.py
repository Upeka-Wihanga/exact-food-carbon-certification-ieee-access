"""Frozen evaluation of screening on previously unused FCID recipe pairs."""

from argparse import ArgumentParser
import gzip
from itertools import chain
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np

from adaptivity_bound import CHECK, STRIPS, TOLERANCE, Continuations, select
from audit_fcid_two_query import ROOT, dump
from fcid_coverage_confirmation import cached_continuation, normalized_observation, pair_ids, recipe_shares
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import (
    B4OneStepVoi, LatentObservations, PolicyComputationCache,
    apply_observation, available_actions, certify_stage26_state, state_value,
)
from food_carbon_cert.stage26.preflight import generate_factor_world
from matched_scoring_benchmark import REGIME, fcid_states, first_ties, ordered_actions, share_law
from run_frozen_evaluation import false_direction, observation_contained
from two_query_reference import Reference

N_PAIRS = 240
SEEDS = tuple(range(27800, 27832))
BOOTSTRAP_SEED = 27901
GRID = (np.arange(17) + .5) / 17
METHODS = ("exact", "screened", "grid17", "B4")
NONINFERIORITY_PP = -0.5
HISTORY = (
    ROOT / "results/current/coverage-followup/matched/design.json",
    ROOT / "results/current/coverage-followup/fcid-confirmation/design.json",
)


def design():
    matched, previous = [json.loads(p.read_text(encoding="utf-8")) for p in HISTORY]
    used = set(chain.from_iterable(
        [record["food_ids"] for record in matched["cases"] if record["source"] == "FCID"]
        + previous["development_ids"] + previous["heldout_ids"]))
    # The loader itself also excludes all archived FCID100 recipe codes.
    population, attrition = fcid_states(10_000)
    fresh = [case for case, ids in zip(population, pair_ids(population), strict=True)
             if used.isdisjoint(ids)]
    cases = fresh[:N_PAIRS]
    all_ids = list(chain.from_iterable(pair_ids(cases)))
    if len(cases) != N_PAIRS or len(set(all_ids)) != 2 * N_PAIRS:
        raise ValueError(f"expected {N_PAIRS} recipe-disjoint fresh pairs")
    hashes = dict(previous["input_sha256"])
    if any(sha256_file(ROOT / name) != digest for name, digest in hashes.items()):
        raise ValueError("source input differs from the previous freeze")
    code = sorted(Path(__file__).parent.glob("*.py"))
    code += sorted((ROOT / "src/food_carbon_cert").rglob("*.py"))
    registry = {
        "cohort": "within-category WWEIA-FCID pairs, recipe-disjoint, first 240 eligible unseen pairs",
        "pair_ids": pair_ids(cases), "groups": [group for _, group, _ in cases],
        "available_fresh_pairs": len(fresh), "previous_fcid_codes_excluded": len(used),
        "source_attrition": attrition, "methods": METHODS, "worlds": SEEDS,
        "share_law": "equal weights at the quarter and three-quarter points of each feasible share interval",
        "starting_regime": REGIME.value, "budget": 2, "cost_per_query": 1,
        "strip_count": STRIPS, "screening_tolerance_pp_under_scoring_law": 100 * TOLERANCE,
        "grid_nodes": len(GRID), "comparator": "B4 selected on separate FCID development pairs",
        "endpoints": [
            "absolute terminal certification difference screened minus exact",
            "ratio of total sequential end-to-end wall time screened over exact",
            "mean query count screened minus exact",
        ],
        "noninferiority_margin_pp": NONINFERIORITY_PP,
        "timing": "fresh per-method cache per pair; method order rotated by pair; plan reused across shared factor worlds",
        "bootstrap": {"replicates": 5000, "seed": BOOTSTRAP_SEED,
                      "paired_axes": ["FCID category", "shared factor world"]},
        "input_sha256": hashes | {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in HISTORY},
        "code_sha256": {p.resolve().relative_to(ROOT).as_posix(): sha256_file(p) for p in code},
    }
    return registry, cases


def first_best(values):
    return next(i for i, value in enumerate(values) if max(values) - value <= 1e-12)


def preparation(initial, name, cache):
    if name == "B4":
        def decide(state, first, observed):
            decision = B4OneStepVoi(cache).choose_action(state, REGIME)
            return decision.action if decision else None

        return decide, None, None

    actions = ordered_actions(initial)
    reference = Reference(initial, actions, share_law(initial, .5))
    if name == "screened":
        options, _, (index, fixed), integrations = select(reference, STRIPS)
        first = options[index]
        count = len(integrations)
    else:
        options = [Continuations(reference, action) for action in actions]
        values = [c.exact() if name == "exact" else c.grid(GRID) for c in options]
        first = options[first_best(values)]
        fixed = None
        count = len(actions) if name == "exact" else 0
    fixed_action = first.actions[fixed] if fixed is not None else None

    def decide(state, previous, observed):
        if previous is None:
            return first.first
        if fixed is not None:
            if fixed_action in available_actions(state, cache):
                return fixed_action
            return None
        if name != "grid17":
            return cached_continuation(reference, initial, state, previous, observed, cache)
        coordinate = normalized_observation(initial, previous, observed)
        if len(first.rows) == 1:
            scores = first.probabilities(first.rows[0], (coordinate,), GRID)
        else:
            # Scoring can condition on actual shares outside the two prior atoms.
            scores = first.probabilities(first.events(coordinate), (), GRID)
        legal = set(available_actions(state, cache))
        ranked = [{"action": action, "score": score} for action, score in
                  zip(first.actions, scores, strict=True) if action is None or action in legal]
        # Match the established grid continuation rule. Stop when already certified,
        # and otherwise pick a second query if one is available.
        non_stop = [row for row in ranked if row["action"] is not None]
        return first_ties(non_stop, "score")[0]["action"] if non_stop else None

    return decide, count, (first, fixed)


def execute(initial, observations, truth, cache, choose):
    current = initial
    first = observed = None
    while current.remaining_budget and not state_value(current, cache).certified:
        action = choose(current, first, observed)
        if action is None:
            break
        if action not in available_actions(current, cache):
            raise AssertionError("unavailable acquisition")
        observed = observations.reveal(action)
        if not observation_contained(current, action, observed):
            raise AssertionError("acquisition incompatible with state")
        current = apply_observation(current, action.acquisition, observed)
        if first is None:
            first = action
    certificate = certify_stage26_state(current)
    if false_direction(certificate.decision, truth):
        raise AssertionError("false-direction certificate")
    certified = state_value(current, cache).certified
    if certified != (certificate.decision.value != "ABSTAIN"):
        raise AssertionError("scoring oracle and deployment oracle disagree")
    return int(certified), current.spent


def observations(initial, mass_a, mass_b, worlds):
    for world in worlds:
        obs = LatentObservations(mass_a[initial.food_a.selected_rank - 1],
                                 mass_b[initial.food_b.selected_rank - 1], world)
        truth = (sum(x * world[key] for x, key in zip(mass_a, initial.food_a.factor_keys, strict=True))
                 - sum(x * world[key] for x, key in zip(mass_b, initial.food_b.factor_keys, strict=True)))
        yield obs, truth


def run_method(name, initial, scenarios):
    start = perf_counter()
    cache = PolicyComputationCache()
    if state_value(initial, cache).certified or not available_actions(initial, cache):
        def decide(state, first, observed):
            return None

        integrations, selection = 0, None
    else:
        decide, integrations, selection = preparation(initial, name, cache)
    setup = perf_counter() - start
    records = [execute(initial, obs, truth, cache, decide) for obs, truth in scenarios]
    elapsed = perf_counter() - start
    return {"records": records, "integrations": integrations,
            "setup_seconds": setup, "elapsed_seconds": elapsed}, selection


def evaluate(cases):
    shares = recipe_shares(cases)
    factors = {key: bounds for _, _, state in cases for key, bounds in state.factor_intervals.items()}
    worlds = [generate_factor_world(factors, seed) for seed in SEEDS]
    outcomes = []
    for i, (_, group, state) in enumerate(cases):
        food_a, food_b = state.food_a.recipe_id, state.food_b.recipe_id
        scenarios = list(observations(state, shares[food_a], shares[food_b], worlds))
        offset = i % len(METHODS)
        runs, selections = {}, {}
        for name in METHODS[offset:] + METHODS[:offset]:
            runs[name], selections[name] = run_method(name, state, scenarios)
        retained = None
        scoring_loss = None
        if selections["exact"] is not None:
            exact, _ = selections["exact"]
            screened, fixed = selections["screened"]
            scored = exact.exact()
            retained = screened.exact() if fixed is None else screened.fixed_values()[fixed]
            scoring_loss = max(0., float(scored - retained))
            if scoring_loss > TOLERANCE + CHECK:
                raise AssertionError(f"screening tolerance exceeded at pair {i}")
        outcomes.append({
            "pair": [food_a, food_b], "category": group,
            "initial_certified": state_value(state).certified,
            "first_actions": len(ordered_actions(state)), "runs": runs,
            "screened_scoring_loss_pp": None if scoring_loss is None else 100 * scoring_loss,
        })
        if (i + 1) % 12 == 0:
            print(f"{i + 1}/{len(cases)} pairs completed", flush=True)
    return outcomes


def summarize(rows):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    categories = sorted({r["category"] for r in rows})
    members = [[i for i, r in enumerate(rows) if r["category"] == category] for category in categories]
    category_draws = rng.integers(len(members), size=(5000, len(members)))
    world_draws = rng.integers(len(SEEDS), size=(5000, len(SEEDS)))
    sizes = np.array([len(group) for group in members])
    resampled_n = sizes[category_draws].sum(axis=1)

    def interval(values, scale):
        group_sums = np.array([values[group].sum(axis=0) for group in members])
        selected = group_sums[category_draws].sum(axis=1)
        draws = np.take_along_axis(selected, world_draws, axis=1).mean(axis=1) / resampled_n
        return (scale * np.quantile(draws, [.025, .975])).tolist()

    data = {name: np.array([r["runs"][name]["records"] for r in rows]) for name in METHODS}
    scores = {
        name: {
            "coverage_pct": float(100 * values[:, :, 0].mean()),
            "mean_queries": float(values[:, :, 1].mean()),
            "mean_queries_per_unresolved_pair_world": float(values[
                [not r["initial_certified"] for r in rows], :, 1].mean()),
            "total_seconds": sum(r["runs"][name]["elapsed_seconds"] for r in rows),
            "median_ms_per_unresolved_pair": 1000 * median(
                r["runs"][name]["elapsed_seconds"] for r in rows if not r["initial_certified"]),
            "exact_first_action_integrations": sum(r["runs"][name]["integrations"] or 0 for r in rows),
        } for name, values in data.items()
    }
    comparisons = {}
    for name in METHODS:
        if name == "screened":
            continue
        delta = data["screened"] - data[name]
        times = {m: np.array([sum(rows[i]["runs"][m]["elapsed_seconds"] for i in group)
                              for group in members])[category_draws].sum(axis=1)
                 for m in ("screened", name)}
        comparisons[name] = {
            "delta_coverage_pp": float(100 * delta[:, :, 0].mean()),
            "coverage_paired_95_ci_pp": interval(delta[:, :, 0], 100),
            "delta_queries": float(delta[:, :, 1].mean()),
            "queries_paired_95_ci": interval(delta[:, :, 1], 1),
            "runtime_ratio": scores["screened"]["total_seconds"] / scores[name]["total_seconds"],
            "runtime_ratio_category_bootstrap_95_ci": np.quantile(
                times["screened"] / times[name], [.025, .975]).tolist(),
        }
    return {
        "pairs": len(rows), "worlds": len(SEEDS), "categories": len(categories),
        "initially_certified_pairs": sum(r["initial_certified"] for r in rows),
        "scores": scores, "screened_minus_comparators": comparisons,
        "noninferiority_met_vs_exact": comparisons["exact"]["coverage_paired_95_ci_pp"][0] > NONINFERIORITY_PP,
        "max_model_loss_pp": max(r["screened_scoring_loss_pp"] or 0 for r in rows),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    registry, cases = design()
    registration = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        dump(registration, registry)
        print(f"Froze {len(cases)} fresh pairs across {len(set(registry['groups']))} categories", flush=True)
        return
    if json.loads(json.dumps(registry)) != json.loads(registration.read_text(encoding="utf-8")):
        raise ValueError("code, input or design differs from registration")
    rows = evaluate(cases)
    with gzip.open(args.output / "outcomes.json.gz", mode="xt", encoding="utf-8") as handle:
        json.dump(rows, handle)
    result = summarize(rows)
    dump(args.output / "summary.json", {
        "design_sha256": sha256_file(registration), "platform": platform.platform(),
        "python": platform.python_version(), "numpy": np.__version__,
        **result,
    })
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
