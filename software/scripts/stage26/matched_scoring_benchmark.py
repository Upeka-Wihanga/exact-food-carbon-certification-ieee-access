"""Evaluate matched two-query scoring on recipe-disjoint Guan and new FCID pairs."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import copy
from decimal import Decimal
from itertools import pairwise
import json
import multiprocessing
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np

from audit_fcid_two_query import INPUTS, TOLERANCE, dump, ordered_actions, rows
from development_headroom import ROOT, load_development
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import (
    ActionKind, FoodSide, Stage26FoodState, Stage26PairState, StartingShareRegime,
    make_starting_share_disclosure, select_share_rank, state_value,
)
from food_carbon_cert.uncertainty import FactorInterval
from run_frozen_evaluation import build_initial_state
from two_query_reference import Reference

SAMPLE_SEEDS = {"Guan61": 27301, "FCID": 27302}
REGIME = StartingShareRegime.PLUS_MINUS_1PP
GRIDS = (5, 9, 17)
DESIGNS = {
    "primary": (0.5, 1, 1),
    "lower_share_atom_75_percent": (0.75, 1, 1),
    "factor_cost_two": (0.5, 1, 2),
    "share_cost_two": (0.5, 2, 1),
}


def disjoint_pairs(groups, source, cap):
    generator = random.Random(SAMPLE_SEEDS[source])
    ordered_groups = []
    for key, recipes in sorted(groups.items()):
        ordered = sorted(recipes)
        generator.shuffle(ordered)
        pairs = list(pairwise(ordered))[::2]
        if pairs:
            ordered_groups.append((key, pairs))
    generator.shuffle(ordered_groups)
    # Round-robin across available categories, then take more per category.
    return [(key, pair) for depth in range(max(len(p) for _, p in ordered_groups))
            for key, pairs in ordered_groups if depth < len(pairs)
            for pair in (pairs[depth],)][:cap]


def guan_states(recipes, model, cap):
    groups = defaultdict(list)
    by_id = {recipe.recipe_id: recipe for recipe in recipes}
    for recipe in recipes:
        if 2 <= len(recipe.ingredients) <= 8:
            groups[recipe.cuisine].append(recipe.recipe_id)
    states = []
    for group, (left, right) in disjoint_pairs(groups, "Guan61", cap):
        initial, _, _, _ = build_initial_state(by_id[left], by_id[right], model, REGIME)
        states.append(("Guan61", group, initial))
    return states, {"source_recipes": len(recipes), "eligible_recipes": sum(map(len, groups.values())),
                    "source_status": "known recipe source, development outcomes previously inspected"}


def fcid_states(cap):
    used = {code for row in rows(INPUTS[1]) for code in (row["food_A"], row["food_B"])}
    by_food = defaultdict(lambda: defaultdict(Decimal))
    for row in rows(INPUTS[0]):
        if row["Mod_Code"] != "0" or row["WWEIA_0510_IND"] != "1":
            continue
        if row["FCID_Code"] and row["Commodity_Weight"]:
            weight = Decimal(row["Commodity_Weight"])
            if weight > 0:
                by_food[row["Food_Code"]][str(int(Decimal(row["FCID_Code"])))] += weight
    intervals = {}
    for row in rows(INPUTS[2]):
        center = float(row["mean"])
        radius = float(row["scaled_sd"]) if row["scaled_sd"] else float("nan")
        lower, upper = ((max(0, center - radius), center + radius) if np.isfinite(radius)
                        else (center * .75, center * 1.25))
        intervals[str(int(Decimal(row["code"])))] = FactorInterval(lower, upper)
    groups = defaultdict(list)
    excluded = Counter()
    for code, composition in by_food.items():
        if code in used:
            excluded["archived FCID100 food code"] += 1
        elif not 2 <= len(composition) <= 8:
            excluded["commodity count outside 2–8"] += 1
        elif not set(composition) <= intervals.keys():
            excluded["missing factor mapping"] += 1
        else:
            groups[code[:2]].append(code)

    def disclosure(code):
        masses = sorted(by_food[code].items(), key=lambda item: (-item[1], int(item[0])))
        keys = tuple(key for key, _ in masses)
        rank = select_share_rank(keys, intervals).rank
        share = masses[rank - 1][1] / sum(weight for _, weight in masses)
        starting = make_starting_share_disclosure(
            ingredient_count=len(keys), rank=rank, latent_share=share, regime=REGIME)
        return Stage26FoodState(code, keys, rank, starting.interval)

    states = []
    for group, (left, right) in disjoint_pairs(groups, "FCID", cap):
        food_a, food_b = disclosure(left), disclosure(right)
        factors = {key: intervals[key] for key in set(food_a.factor_keys + food_b.factor_keys)}
        states.append(("FCID", group, Stage26PairState(food_a, food_b, factors, frozenset(), 2)))
    return states, {
        "source_recipes": len(by_food), "eligible_recipes": sum(map(len, groups.values())),
        "excluded": excluded,
        "source_status": "independent of Guan; disjoint from the archived FCID100 recipe IDs",
    }


def share_law(state, lower_weight):
    atoms = {}
    for side, food in ((FoodSide.A, state.food_a), (FoodSide.B, state.food_b)):
        lower, upper = food.share_interval.lower, food.share_interval.upper
        atoms[side] = (
            (float(lower + (upper - lower) * Decimal(".25")), lower_weight),
            (float(lower + (upper - lower) * Decimal(".75")), 1 - lower_weight),
        )
        if not all(food.share_interval.contains(value) for value, _ in atoms[side]):
            raise AssertionError("share prior lies outside the current interval")
    return atoms


def first_ties(scores, key):
    best = max(row[key] for row in scores)
    return [row for row in scores if best - row[key] <= 1e-12]


def immediate_value(reference, first):
    if first.kind is ActionKind.FACTOR:
        return reference.event_for((first, None)).mass()
    return sum(weight for value, weight in reference.law(first)
               if reference.event_for((first, value)).includes(()))


def evaluate_case(task):
    source, group, initial = task
    started = perf_counter()
    actions = ordered_actions(initial)
    primary = Reference(initial, actions, share_law(initial, .5))
    certified = primary.event_for().includes(())
    if certified != state_value(initial).certified:
        raise AssertionError("initial certificate disagrees with the frozen engine")
    outcome = {"source": source, "group": group,
               "food_ids": [initial.food_a.recipe_id, initial.food_b.recipe_id],
               "action_count": len(actions), "initial_certified": certified, "designs": {}}
    for label, (lower_weight, share_cost, factor_cost) in DESIGNS.items():
        reference = copy(primary)
        reference.atoms = share_law(initial, lower_weight)
        grids = GRIDS if label == "primary" else (9,)
        if certified or not actions:
            outcome["designs"][label] = {
                "exact_coverage": float(certified), "greedy_coverage": float(certified),
                "grids": {grid: {"coverage": float(certified), "first_loss": 0.0,
                                 "full_loss": 0.0, "choice_changed": False,
                                 "suboptimal_enclosed": False, "suboptimal_estimate": False}
                          for grid in grids},
            }
            continue
        results = {grid: [] for grid in grids}
        grid_times = dict.fromkeys(grids, 0.0)
        costs = {ActionKind.SHARE: share_cost, ActionKind.FACTOR: factor_cost}
        for first in actions:
            restricted = copy(reference)
            restricted.actions = tuple(action for action in actions if
                                       action == first or costs[first.kind] + costs[action.kind] <= 2)
            one_step = immediate_value(reference, first)
            for grid in grids:
                start = perf_counter()
                score = restricted.score(first, grid_size=grid, cell_size=48)
                grid_times[grid] += perf_counter() - start
                if not score["cell_lower"] - TOLERANCE <= score["reference"] <= score["cell_upper"] + TOLERANCE:
                    raise AssertionError((source, outcome["food_ids"], grid, first.action_id, score))
                results[grid].append({"action": first.action_id, "one_step": one_step, **score})
        main_scores = results[grids[0]]
        best_set = first_ties(main_scores, "reference")
        exact = max(row["reference"] for row in main_scores)
        greedy = first_ties(main_scores, "one_step")[0]
        design = {"exact_coverage": exact, "greedy_coverage": greedy["reference"],
                  "greedy_first": greedy["action"], "exact_first_set": [r["action"] for r in best_set],
                  "scores": results, "combined_scoring_seconds": grid_times, "grids": {}}
        for grid, scores in results.items():
            if any(abs(lhs["reference"] - rhs["reference"]) > TOLERANCE
                   for lhs, rhs in zip(main_scores, scores, strict=True)):
                raise AssertionError("continuous reference changed with grid resolution")
            tied = first_ties(scores, "grid")
            winner = tied[0]
            if winner["grid_policy_value"] > exact + TOLERANCE:
                raise AssertionError("grid policy exceeds the reference optimum")
            design["grids"][grid] = {
                "first": winner["action"], "ties": [row["action"] for row in tied],
                "coverage": winner["grid_policy_value"],
                "first_loss": max(0., exact - winner["reference"]),
                "full_loss": max(0., exact - winner["grid_policy_value"]),
                "choice_changed": winner["action"] != best_set[0]["action"],
                "suboptimal_enclosed": (
                    max(row["cell_lower"] for row in scores) > winner["cell_upper"] + TOLERANCE),
                "suboptimal_estimate": exact - winner["reference"] > 1e-12,
                "mean_action_score_error": float(np.mean([abs(row["grid"] - row["reference"])
                                                         for row in scores])),
            }
        outcome["designs"][label] = design
    outcome["runtime_seconds"] = perf_counter() - started
    return outcome


def pp_summary(values, rng, groups):
    samples = np.array(values)
    cells = [samples[[j for j, key in enumerate(groups) if key == name]]
             for name in sorted(set(groups))]
    draws = sum(cell[rng.integers(len(cell), size=(5000, len(cell)))].sum(axis=1)
                for cell in cells) / len(samples)
    return {"mean": float(100 * samples.mean()),
            "conditional_bootstrap_95": (100 * np.quantile(draws, [.025, .975])).tolist(),
            "median": float(100 * np.median(samples)), "maximum": float(100 * samples.max())}


def summarize(outcomes):
    rng = np.random.default_rng(27303)
    results = {}
    for source in SAMPLE_SEEDS:
        cases = [row for row in outcomes if row["source"] == source]
        groups = [row["group"] for row in cases]
        summary = {"pairs": len(cases), "groups": dict(Counter(groups)),
                   "initial_certified": sum(row["initial_certified"] for row in cases),
                   "designs": {}}
        for label in DESIGNS:
            designs = [row["designs"][label] for row in cases]
            result = {
                "exact_coverage_pct": float(100 * np.mean([r["exact_coverage"] for r in designs])),
                "greedy_coverage_pct": float(100 * np.mean([r["greedy_coverage"] for r in designs])),
                "exact_minus_greedy_pp": pp_summary(
                    [r["exact_coverage"] - r["greedy_coverage"] for r in designs], rng, groups),
                "grids": {},
            }
            for grid in designs[0]["grids"]:
                scores = [row["grids"][grid] for row in designs]
                runtimes = [row["combined_scoring_seconds"][grid] for row in designs
                            if "combined_scoring_seconds" in row]
                result["grids"][grid] = {
                    "changed": sum(r["choice_changed"] for r in scores),
                    "suboptimal_by_reference": sum(r["suboptimal_estimate"] for r in scores),
                    "suboptimal_by_cell_enclosure": sum(r["suboptimal_enclosed"] for r in scores),
                    "grid_coverage_pct": float(100 * np.mean([r["coverage"] for r in scores])),
                    "first_action_loss_pp": pp_summary([r["first_loss"] for r in scores], rng, groups),
                    "full_policy_loss_pp": pp_summary([r["full_loss"] for r in scores], rng, groups),
                    "median_combined_scoring_seconds": float(np.median(runtimes)) if runtimes else None,
                }
            summary["designs"][label] = result
        results[source] = summary
    return results


def load_cases(cap):
    path, recipes, model = load_development()
    guan, guan_attrition = guan_states(recipes, model, cap)
    fcid, fcid_attrition = fcid_states(cap)
    cases = guan + fcid
    receipt_paths = [Path(__file__), Path(__file__).with_name("development_headroom.py"),
                     Path(__file__).with_name("two_query_reference.py"),
                     Path(__file__).with_name("audit_fcid_two_query.py"),
                     Path(__file__).with_name("run_frozen_evaluation.py")]
    receipt_paths += sorted((ROOT / "src/food_carbon_cert").rglob("*.py"))
    receipt = {
        "parent_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "input_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in (path, *INPUTS)},
        "code_sha256": {p.resolve().relative_to(ROOT).as_posix(): sha256_file(p) for p in receipt_paths},
        "cohorts": {"Guan61": guan_attrition, "FCID": fcid_attrition},
        "capped_pairs_per_source": cap, "sample_seeds": SAMPLE_SEEDS, "bootstrap_seed": 27303,
        "starting_regime": REGIME.value, "designs": DESIGNS, "primary_grids": GRIDS,
        "sensitivity_grid": 9, "cell_enclosure_size": 48, "certificate_margin": 1e-12,
        "factor_law": "independent continuous uniform, sharing a value for each factor key",
        "share_atoms": "quarter and three-quarter points of each feasible interval",
        "ties": "share before factor, then canonical action ID; 1e-12 first-action tolerance",
        "comparator": "continuous greedy one-step, then continuous greedy for the remaining query",
        "pairing": "within cuisine or first two FCID digits; recipe-disjoint seeded pairs; category round-robin",
        "cases": [{"source": source, "group": group,
                   "food_ids": [state.food_a.recipe_id, state.food_b.recipe_id],
                   "action_ids": [action.action_id for action in ordered_actions(state)]}
                  for source, group, state in cases],
    }
    return receipt, cases


def run(mode, output, cap):
    started = perf_counter()
    receipt, cases = load_cases(cap)
    design = output / "design.json"
    if mode == "register":
        output.mkdir(parents=True)
        dump(design, receipt)
        print(f"Registered {len(cases)} pairs", flush=True)
        return
    registered = json.loads(design.read_text(encoding="utf-8"))
    if json.loads(json.dumps(receipt)) != registered:
        raise ValueError("registered inputs, pairs, settings or code changed")
    results = []
    with multiprocessing.get_context("spawn").Pool(min(8, os.cpu_count() or 1)) as pool:
        for result in pool.imap_unordered(evaluate_case, cases):
            results.append(result)
            print(f"Completed {len(results)}/{len(cases)} pairs ({result['source']})", flush=True)
    results.sort(key=lambda item: (item["source"], item["group"], item["food_ids"]))
    dump(output / "scores.json", results)
    dump(output / "summary.json", {"design_sha256": sha256_file(design),
                                   "runtime_seconds": perf_counter() - started,
                                   "sources": summarize(results)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--cap", type=int, default=24)
    args = parser.parse_args()
    if args.cap < 1:
        parser.error("cap must be positive")
    run(args.mode, args.output, args.cap)
