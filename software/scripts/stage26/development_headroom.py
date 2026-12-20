"""Check the coverage ceiling at budgets two and three on Guan61 development data."""

import argparse
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np

from run_frozen_evaluation import (
    BASELINE_IDS, REGIMES, ROOT, B0ShareOnly, B1FactorOnly, B2FixedStaged,
    B3WidthMixed, B4OneStepVoi, LatentObservations, PolicyComputationCache,
    apply_observation, available_actions, build_initial_state, build_m2_factor_model,
    build_within_cuisine_pairs, execute_policy,
    latent_difference, load_guan, load_source_manifest, normalize_guan_factor_table,
    reconstruct_guan_cohort, run_hindsight_ceiling, state_value,
)
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import certify_stage26_state
from food_carbon_cert.stage26.preflight import generate_factor_world
from run_frozen_evaluation import false_direction, observation_contained

POLICIES = (B0ShareOnly, B1FactorOnly, B2FixedStaged, B3WidthMixed, B4OneStepVoi)
SAFETY = ("containment_failures", "false_direction", "budget_violation",
          "repeated_action", "post_certificate_action")


class B2WithGreedyThird(B2FixedStaged):
    """Keep the registered staged choices, then use B4 for query three."""

    def choose_action(self, state, regime):
        if state.spent == 2:
            return B4OneStepVoi(self.cache).choose_action(state, regime)
        return super().choose_action(state, regime)


def load_development():
    source_manifest = load_source_manifest(ROOT / "data/manifests/source_files.json")
    expected = source_manifest.by_category("guan_external_recipe_workbook")
    path = ROOT / "data/raw" / expected.expected_filename
    source = load_guan(path, expected=expected)
    factors = normalize_guan_factor_table(source)
    cohort = reconstruct_guan_cohort(source, factors=factors)
    model = build_m2_factor_model(cohort.eligible_recipes, factors)
    return path, cohort.eligible_recipes, model


def can_certify(state, observations, cache, truth, seen):
    # The observable state depends on the revealed variables, not their order.
    if state.observed_factor_keys or state.food_a.share_observed or state.food_b.share_observed:
        key = (state.observed_factor_keys, state.food_a.share_observed, state.food_b.share_observed)
        if key in seen:
            return False
        seen.add(key)
    if state_value(state, cache).certified:
        if false_direction(certify_stage26_state(state).decision, truth):
            raise AssertionError("false hindsight certification")
        return True
    if not state.remaining_budget:
        return False
    for action in available_actions(state, cache):
        value = observations.reveal(action)
        if not observation_contained(state, action, value):
            raise AssertionError("out-of-set oracle observation")
        updated = apply_observation(state, action.acquisition, value)
        if can_certify(updated, observations, cache, truth, seen):
            return True
    return False


def evaluate(task):
    pair, recipe_a, recipe_b, model, worlds = task
    rows = []
    for regime in REGIMES:
        start, rank_a, rank_b, keys = build_initial_state(recipe_a, recipe_b, model, regime)
        cache = PolicyComputationCache()
        policies = tuple((B2WithGreedyThird if cls is B2FixedStaged else cls)(cache)
                         for cls in POLICIES)
        for seed, world in worlds.items():
            observations = LatentObservations(
                float(recipe_a.ingredients[rank_a - 1].share),
                float(recipe_b.ingredients[rank_b - 1].share),
                {key: world[key] for key in keys},
            )
            truth = latent_difference(recipe_a, recipe_b, world)
            for budget in (2, 3):
                initial = replace(start, budget=budget)
                baselines = {}
                for name, policy in zip(BASELINE_IDS, policies, strict=True):
                    record = execute_policy(policy, initial, observations, pair, recipe_a,
                                            recipe_b, regime, seed, truth)
                    if any(record[field] for field in SAFETY):
                        raise AssertionError((pair.pair_id, budget, name, record))
                    baselines[name] = record["terminal_certified"]
                hindsight = can_certify(initial, observations, cache, truth, set())
                if hindsight < max(baselines.values()):
                    raise AssertionError("baseline exceeds hindsight")
                if seed == next(iter(worlds)):
                    if hindsight != run_hindsight_ceiling(
                            initial, observations, cache).terminal_certified:
                        raise AssertionError("boolean oracle disagrees with frozen oracle")
                rows.append({
                    "pair": pair.pair_id, "cuisine": pair.cuisine, "regime": regime.value,
                    "seed": seed, "budget": budget, **baselines, "H": int(hindsight),
                })
            cache.clear()
    return rows


def run(output, pairs_per_cuisine, worlds_count):
    started = perf_counter()
    path, recipes, model = load_development()
    by_id = {recipe.recipe_id: recipe for recipe in recipes}
    pairs = build_within_cuisine_pairs(recipes)
    cuisines = sorted({pair.cuisine for pair in pairs})
    rng = random.Random(27101)
    selected = [
        pair for cuisine in cuisines
        for pair in rng.sample(sorted((p for p in pairs if p.cuisine == cuisine),
                                      key=lambda p: p.pair_id),
                               min(pairs_per_cuisine, sum(p.cuisine == cuisine for p in pairs)))
    ]
    seeds = tuple(range(27120, 27120 + worlds_count))
    worlds = {seed: generate_factor_world(model.intervals, seed) for seed in seeds}
    tasks = [(p, by_id[p.recipe_a_id], by_id[p.recipe_b_id], model, worlds) for p in selected]
    output.mkdir(parents=True)
    design = {
        "scope": "development only; Guan61 M2 and Stage 26 action rules",
        "budgets": [2, 3], "pair_seed": 27101, "world_seeds": seeds,
        "B2_at_budget_3": "frozen staged first two choices followed by B4",
        "pair_ids": [p.pair_id for p in selected],
        "regimes": [r.value for r in REGIMES], "data_sha256": sha256_file(path),
        "code_sha256": sha256_file(Path(__file__)),
        "parent_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    }
    (output / "design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    results = []
    with multiprocessing.get_context("spawn").Pool(min(8, os.cpu_count() or 1)) as pool:
        for records in pool.imap_unordered(evaluate, tasks):
            results.extend(records)
            print(f"Completed {len(results) // (len(REGIMES) * worlds_count * 2)}/{len(tasks)} pairs",
                  flush=True)
    results.sort(key=lambda r: (r["pair"], r["budget"], r["regime"], r["seed"]))
    (output / "outcomes.json").write_text(json.dumps(results) + "\n", encoding="utf-8")
    summaries = {}
    for budget in (2, 3):
        keys = (*BASELINE_IDS, "H")
        by_cuisine = {}
        for cuisine in cuisines:
            subset = [r for r in results if r["budget"] == budget and r["cuisine"] == cuisine]
            by_cuisine[cuisine] = {key: float(np.mean([r[key] for r in subset])) for key in keys}
        coverage = {key: float(np.mean([r[key] for r in by_cuisine.values()])) for key in keys}
        strongest = max(BASELINE_IDS, key=coverage.get)
        summaries[budget] = {
            "coverage": coverage, "coverage_by_cuisine": by_cuisine,
            "strongest_development_baseline": strongest,
            "headroom_pp": 100 * (coverage["H"] - coverage[strongest]),
        }
    summary = {"trajectories_per_policy": len(results), "budgets": summaries,
               "runtime_seconds": perf_counter() - started}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: dict(coverage=v["coverage"], headroom_pp=v["headroom_pp"])
                      for k, v in summaries.items()}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs-per-cuisine", type=int, default=4)
    parser.add_argument("--worlds", type=int, default=12)
    args = parser.parse_args()
    if min(args.pairs_per_cuisine, args.worlds) < 1:
        parser.error("sample sizes must be positive")
    run(args.output, args.pairs_per_cuisine, args.worlds)
