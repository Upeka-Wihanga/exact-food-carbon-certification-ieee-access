"""Test terminal coverage on new FCID pairs using actual recipe shares."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_fcid_two_query import INPUTS, dump, rows
from development_headroom import BASELINE_IDS, POLICIES, ROOT
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import (
    ActionKind, FoodSide, LatentObservations, PolicyComputationCache,
    apply_observation, available_actions, certify_stage26_state, state_value,
)
from food_carbon_cert.stage26.preflight import generate_factor_world
from matched_scoring_benchmark import (
    REGIME, fcid_states, first_ties, immediate_value, load_cases, ordered_actions,
    share_law,
)
from run_frozen_evaluation import false_direction, observation_contained
from two_query_reference import Reference, area

BASELINES = (*BASELINE_IDS, "continuous_greedy", "static_two_query")
METHODS = (*BASELINES, "exact_two_query")
FIRST_WORLD = 27420
WORLD_COUNT = 48
DEVELOPMENT_PAIRS = 48
HELDOUT_PAIRS = 144
BOOTSTRAP_SEED = 27601


def recipe_shares(cases):
    keys_by_code = {food.recipe_id: food.factor_keys for _, _, state in cases
                    for food in (state.food_a, state.food_b)}
    weights = defaultdict(lambda: defaultdict(float))
    for row in rows(INPUTS[0]):
        code = row["Food_Code"]
        if code in keys_by_code and row["Mod_Code"] == "0" and row["WWEIA_0510_IND"] == "1":
            if row["FCID_Code"] and row["Commodity_Weight"]:
                weight = float(row["Commodity_Weight"])
                if weight > 0:
                    weights[code][str(int(float(row["FCID_Code"])))] += weight
    return {code: [mass / sum(weights[code].values()) for mass in
                   (weights[code][key] for key in ingredient_keys)]
            for code, ingredient_keys in keys_by_code.items()}


def static_value(reference, actions):
    factors = tuple((action, None) for action in actions if action.kind is ActionKind.FACTOR)
    shares = [action for action in actions if action.kind is ActionKind.SHARE]
    if len(factors) == 2:
        return sum(area(region.polygon) for region in reference.event_for(*factors).directions)
    if len(factors) == 1:
        return sum(weight * reference.event_for(*factors, (shares[0], value)).mass()
                   for value, weight in reference.law(shares[0]))
    left, right = shares
    return sum(a_weight * b_weight
               for a, a_weight in reference.law(left) for b, b_weight in reference.law(right)
               if reference.event_for((left, a), (right, b)).includes(()))


def normalized_observation(initial, action, observed):
    if action.kind is ActionKind.SHARE:
        return observed
    factor = initial.factor_intervals[action.acquisition.factor_key]
    return (observed - factor.lower) / (factor.upper - factor.lower)


def conditional_value(reference, first, observed, second):
    events = reference.event_for
    left = first, observed
    coords = (observed,) if first.kind is ActionKind.FACTOR else ()
    if second.kind is ActionKind.FACTOR:
        return events(left, (second, None)).mass(coords)
    return sum(weight for value, weight in reference.law(second)
               if events(left, (second, value)).includes(coords))


def cached_continuation(reference, start, state, first, observed, cache):
    choices = ordered_actions(state)
    if not choices:
        return None
    coordinate = normalized_observation(start, first, observed)
    ranked = [{"action": action, "value": conditional_value(reference, first, coordinate, action)}
              for action in choices]
    return first_ties(ranked, "value")[0]["action"]


def execute(start, observations, truth, cache, choose):
    state = start
    first = None
    observed = None
    while state.remaining_budget and not state_value(state, cache).certified:
        action = choose(state, first, observed)
        if action is None:
            break
        if action not in available_actions(state, cache):
            raise AssertionError("policy chose an unavailable action")
        observed = observations.reveal(action)
        if not observation_contained(state, action, observed):
            raise AssertionError("observation outside its uncertainty set")
        state = apply_observation(state, action.acquisition, observed)
        if first is None:
            first = action
    result = certify_stage26_state(state)
    if false_direction(result.decision, truth):
        raise AssertionError("false-direction certificate")
    return int(state_value(state, cache).certified)


def score_pair(task):
    state, share_a, share_b, worlds, names = task
    cache = PolicyComputationCache()
    actions = ordered_actions(state)
    if state_value(state, cache).certified:
        return {name: [1] * len(worlds) for name in names}
    if not actions:
        return {name: [0] * len(worlds) for name in names}
    reference = Reference(state, actions, share_law(state, .5))
    initial = [{"action": action, "value": immediate_value(reference, action)}
               for action in actions]
    greedy = first_ties(initial, "value")[0]["action"]
    best_static = None
    if "static_two_query" in names:
        sequences = [{"action": (score["action"],), "value": score["value"]} for score in initial]
        sequences += [{"action": choice, "value": static_value(reference, choice)}
                      for choice in combinations(actions, 2)]
        best_static = first_ties(sequences, "value")[0]["action"]
    best_exact = None
    if "exact_two_query" in names:
        scored = [{"action": action, "value": reference.score(action, grid_size=5, cell_size=24)["reference"]}
                  for action in actions]
        best_exact = first_ties(scored, "value")[0]["action"]
    selectors = {}
    for name, cls in zip(BASELINE_IDS, POLICIES, strict=True):
        if name in names:
            policy = cls(cache)

            def choose(current, first, observed, policy=policy):
                decision = policy.choose_action(current, REGIME)
                return decision.action if decision is not None else None

            selectors[name] = choose

    def exact(current, first, observed):
        if first is None:
            return best_exact
        return cached_continuation(reference, state, current, first, observed, cache)

    def one_step(current, first, observed):
        if first is None:
            return greedy
        return cached_continuation(reference, state, current, first, observed, cache)

    def static(current, first, observed):
        if first is None:
            return best_static[0]
        if len(best_static) == 2 and best_static[1] in available_actions(current, cache):
            return best_static[1]
        return None

    selectors.update(continuous_greedy=one_step, static_two_query=static, exact_two_query=exact)
    result = {name: [] for name in names}
    for world in worlds:
        observations = LatentObservations(
            share_a[state.food_a.selected_rank - 1], share_b[state.food_b.selected_rank - 1], world
        )
        truth = (sum(mass * world[key] for mass, key in zip(share_a, state.food_a.factor_keys, strict=True))
                 - sum(mass * world[key] for mass, key in zip(share_b, state.food_b.factor_keys, strict=True)))
        for name in names:
            result[name].append(execute(state, observations, truth, cache, selectors[name]))
        # Factor observations are different in every world; keep only recipe geometries.
        cache.state_values.clear()
        cache.available_action_sets.clear()
        cache.immediate_scores.clear()
        cache.decisions.clear()
    return result


def pair_ids(cases):
    return [[state.food_a.recipe_id, state.food_b.recipe_id] for _, _, state in cases]


def build_design():
    receipt, matched = load_cases(24)
    matched_codes = {code for pair in pair_ids([c for c in matched if c[0] == "FCID"]) for code in pair}
    raw, attrition = fcid_states(DEVELOPMENT_PAIRS + HELDOUT_PAIRS + len(matched_codes))
    allowed = [case for case, ids in zip(raw, pair_ids(raw), strict=True) if not matched_codes.intersection(ids)]
    cases = allowed[:DEVELOPMENT_PAIRS + HELDOUT_PAIRS]
    if len(cases) != DEVELOPMENT_PAIRS + HELDOUT_PAIRS:
        raise AssertionError("insufficient recipe-disjoint cases")
    receipt["code_sha256"][Path(__file__).resolve().relative_to(ROOT).as_posix()] = sha256_file(Path(__file__))
    receipt.pop("cases")
    receipt.update({
        "primary_endpoint": "terminal robust certification with actual recipe shares and shared simulated factor worlds",
        "eligible_cohort": attrition,
        "development_ids": pair_ids(cases[:DEVELOPMENT_PAIRS]),
        "heldout_ids": pair_ids(cases[DEVELOPMENT_PAIRS:]),
        "categories": [group for _, group, _ in cases],
        "factor_seeds": list(range(FIRST_WORLD, FIRST_WORLD + WORLD_COUNT)),
        "baselines": list(BASELINES),
        "selection": "highest unweighted mean coverage across development pairs and worlds, then baseline order",
        "primary_threshold_pp": 5,
        "pass_rule": "point estimate >=5 pp and paired 95% interval lower limit > 0",
        "bootstrap": "5000 paired replicates, independently resample FCID categories and shared factor worlds",
        "share_scoring": "equal-weight feasible quarter and three-quarter atoms; evaluation reveals actual recipe share",
        "budget": 2,
    })
    return receipt, cases


def run_pool(cases, names, label):
    shares = recipe_shares(cases)
    factor_intervals = {key: bounds for _, _, state in cases for key, bounds in state.factor_intervals.items()}
    worlds = [generate_factor_world(factor_intervals, seed)
              for seed in range(FIRST_WORLD, FIRST_WORLD + WORLD_COUNT)]
    tasks = [(state, shares[state.food_a.recipe_id], shares[state.food_b.recipe_id],
              [{key: world[key] for key in state.factor_intervals} for world in worlds], names)
             for _, _, state in cases]
    with multiprocessing.get_context("spawn").Pool(min(12, os.cpu_count() or 1)) as pool:
        results = []
        for result in pool.imap(score_pair, tasks, chunksize=1):
            results.append(result)
            if len(results) % 12 == 0:
                print(f"{label}: {len(results)}/{len(tasks)} pairs", flush=True)
    return results


def paired_interval(outcomes, comparator, case_categories):
    delta = np.array([row["exact_two_query"] for row in outcomes]) - np.array(
        [row[comparator] for row in outcomes])
    groups = sorted(set(case_categories))
    indexes = [np.flatnonzero(np.array(case_categories) == group) for group in groups]
    sums = np.array([delta[index].sum(axis=0) for index in indexes])
    sizes = np.array([len(index) for index in indexes])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    selected_groups = rng.integers(len(groups), size=(5000, len(groups)))
    selected_worlds = rng.integers(WORLD_COUNT, size=(5000, WORLD_COUNT))
    sampled = sums[selected_groups].sum(axis=1)
    draws = np.take_along_axis(sampled, selected_worlds, axis=1).mean(axis=1)
    draws /= sizes[selected_groups].sum(axis=1)
    return (100 * np.quantile(draws, [.025, .975])).tolist()


def run(mode, output):
    started = perf_counter()
    design, cases = build_design()
    registry = output / "design.json"
    if mode == "register":
        output.mkdir(parents=True)
        dump(registry, design)
        print(f"Registered {DEVELOPMENT_PAIRS} development and {HELDOUT_PAIRS} holdout pairs", flush=True)
        return
    if json.loads(json.dumps(design)) != json.loads(registry.read_text(encoding="utf-8")):
        raise ValueError("registered inputs, recipes, settings or code changed")
    development = run_pool(cases[:DEVELOPMENT_PAIRS], BASELINES, "Development")
    coverage = {name: float(np.mean([row[name] for row in development])) for name in BASELINES}
    champion = max(BASELINES, key=coverage.get)
    dump(output / "development.json", {"coverage": coverage, "champion": champion,
                                        "paired_outcomes": development})
    print(f"Development comparator frozen: {champion}, {coverage[champion]:.3%}", flush=True)
    heldout = cases[DEVELOPMENT_PAIRS:]
    results = run_pool(heldout, METHODS, "Holdout")
    dump(output / "holdout_outcomes.json", results)
    coverage = {name: float(np.mean([row[name] for row in results])) for name in METHODS}
    delta = 100 * (coverage["exact_two_query"] - coverage[champion])
    interval = paired_interval(results, champion, [group for _, group, _ in heldout])
    dump(output / "summary.json", {
        "design_sha256": sha256_file(registry), "coverage": coverage, "champion": champion,
        "difference_pp": delta, "paired_95_ci_pp": interval,
        "pass": delta >= 5 and interval[0] > 0,
        "groups": len({group for _, group, _ in heldout}),
        "pairs": len(heldout), "worlds": WORLD_COUNT,
        "safety": "fail-fast on any illegal acquisition, out-of-set observation or false direction",
        "runtime_seconds": perf_counter() - started,
    })
    print(f"Holdout difference: {delta:+.3f} pp, paired 95% CI {interval}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    run(arguments.mode, arguments.output)
