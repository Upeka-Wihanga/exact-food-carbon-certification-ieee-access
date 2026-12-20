"""Explore width-based tie breaking on the existing FCID development split."""

import argparse
import multiprocessing
from pathlib import Path
from time import perf_counter

from audit_fcid_two_query import dump
from fcid_coverage_confirmation import (
    DEVELOPMENT_PAIRS, FIRST_WORLD, WORLD_COUNT, build_design, conditional_value,
    execute, normalized_observation, recipe_shares,
)
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import LatentObservations, PolicyComputationCache, score_immediate_action
from food_carbon_cert.stage26.preflight import generate_factor_world
from matched_scoring_benchmark import first_ties, ordered_actions, share_law
from two_query_reference import Reference


def compare(task):
    initial, shares_a, shares_b, worlds = task
    actions = ordered_actions(initial)
    reference = Reference(initial, actions, share_law(initial, .5))
    initial_scores = []
    cache = PolicyComputationCache()
    outcomes = []
    for world in worlds:
        obs = LatentObservations(shares_a[initial.food_a.selected_rank - 1],
                                 shares_b[initial.food_b.selected_rank - 1], world)
        truth = (sum(x * world[key] for x, key in zip(shares_a, initial.food_a.factor_keys, strict=True))
                 - sum(x * world[key] for x, key in zip(shares_b, initial.food_b.factor_keys, strict=True)))

        def select(state, first, observed, prefer_width):
            if first is None:
                if not initial_scores:
                    initial_scores.extend({"action": a, "value": reference.score(a, grid_size=5, cell_size=24)["reference"]}
                                          for a in actions)
                scores = initial_scores
            else:
                coordinate = normalized_observation(initial, first, observed)
                scores = [{"action": a, "value": conditional_value(reference, first, coordinate, a)}
                          for a in ordered_actions(state)]
            if not scores:
                return None
            tied = first_ties(scores, "value")
            if prefer_width and len(tied) > 1:
                return max(tied, key=lambda row: score_immediate_action(
                    state, row["action"], cache).expected_width_reduction)["action"]
            return tied[0]["action"]

        outcomes.append([execute(initial, obs, truth, cache, lambda s, a, x: select(s, a, x, False)),
                         execute(initial, obs, truth, cache, lambda s, a, x: select(s, a, x, True))])
        cache.clear()
    return outcomes


def run(output):
    started = perf_counter()
    design, cases = build_design()
    development = cases[:DEVELOPMENT_PAIRS]
    shares = recipe_shares(development)
    intervals = {key: interval for _, _, state in development for key, interval in state.factor_intervals.items()}
    seeds = range(FIRST_WORLD, FIRST_WORLD + WORLD_COUNT)
    worlds = [generate_factor_world(intervals, seed) for seed in seeds]
    tasks = [(state, shares[state.food_a.recipe_id], shares[state.food_b.recipe_id],
              [{k: world[k] for k in state.factor_intervals} for world in worlds])
             for _, _, state in development]
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        rows = pool.map(compare, tasks)
    counts = [0, 0]
    gains = losses = 0
    for pair in rows:
        for old, new in pair:
            counts[0] += old
            counts[1] += new
            gains += new > old
            losses += old > new
    total = len(rows) * len(worlds)
    result = {
        "scope": "exploratory FCID development only",
        "method": "exact two-query scores with immediate expected width reduction breaking ties",
        "metrics": {"pairs": len(rows), "worlds": len(worlds), "counts": counts,
                    "coverage_pct": [100 * x / total for x in counts],
                    "delta_pp": 100 * (counts[1] - counts[0]) / total,
                    "gains": gains, "losses": losses},
        "pair_ids": design["development_ids"], "seeds": list(seeds),
        "paired_outcomes_original_then_refined": rows,
        "input_sha256": design["input_sha256"],
        "code_sha256": design["code_sha256"] | {Path(__file__).name: sha256_file(Path(__file__))},
        "runtime_seconds": perf_counter() - started,
    }
    dump(output, result)
    print(result["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
