"""Audit the opportunity and evidence behind the coverage follow-up."""

from argparse import ArgumentParser
import gzip
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_fcid_two_query import dump
from development_headroom import can_certify
from fcid_coverage_confirmation import (
    BASELINES, BOOTSTRAP_SEED, DEVELOPMENT_PAIRS, FIRST_WORLD, WORLD_COUNT,
    build_design, paired_interval, recipe_shares,
)
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import LatentObservations, PolicyComputationCache
from food_carbon_cert.stage26.preflight import generate_factor_world


def oracle_pair(task):
    initial, left, right, worlds = task
    outcomes = []
    for world in worlds:
        observations = LatentObservations(left[initial.food_a.selected_rank - 1],
                                         right[initial.food_b.selected_rank - 1], world)
        truth = (sum(x * world[key] for x, key in zip(left, initial.food_a.factor_keys, strict=True))
                 - sum(x * world[key] for x, key in zip(right, initial.food_b.factor_keys, strict=True)))
        outcomes.append(int(can_certify(initial, observations, PolicyComputationCache(), truth, set())))
    return outcomes


def confirmation_audit(location, replay):
    registration, all_cases = build_design()
    design = location / "design.json"
    if json.loads(json.dumps(registration)) != json.loads(design.read_text(encoding="utf-8")):
        raise AssertionError("confirmation registry does not match the replay inputs")
    for file in ("design.json", "development.json", "holdout_outcomes.json"):
        if sha256_file(location / file) != sha256_file(replay / file):
            raise AssertionError(f"replay mismatch in {file}")
    summary = json.loads((location / "summary.json").read_text(encoding="utf-8"))
    replay_summary = json.loads((replay / "summary.json").read_text(encoding="utf-8"))
    if any(summary[key] != replay_summary[key] for key in summary if key != "runtime_seconds"):
        raise AssertionError("replay summary changed")
    outcomes = json.loads((location / "holdout_outcomes.json").read_text(encoding="utf-8"))
    development = json.loads((location / "development.json").read_text(encoding="utf-8"))
    selected = max(BASELINES, key=lambda name: np.mean([row[name] for row in development["paired_outcomes"]]))
    if selected != development["champion"] or selected != summary["champion"]:
        raise AssertionError("comparator selection changed")
    heldout = all_cases[DEVELOPMENT_PAIRS:]
    if not np.allclose(summary["paired_95_ci_pp"],
                       paired_interval(outcomes, selected, [group for _, group, _ in heldout])):
        raise AssertionError("paired interval changed")
    shares = recipe_shares(heldout)
    intervals = {key: value for _, _, state in heldout for key, value in state.factor_intervals.items()}
    worlds = [generate_factor_world(intervals, seed) for seed in range(FIRST_WORLD, FIRST_WORLD + WORLD_COUNT)]
    tasks = [(state, shares[state.food_a.recipe_id], shares[state.food_b.recipe_id],
              [{key: world[key] for key in state.factor_intervals} for world in worlds])
             for _, _, state in heldout]
    oracle = []
    with multiprocessing.get_context("spawn").Pool(min(12, os.cpu_count() or 1)) as pool:
        for item in pool.imap(oracle_pair, tasks):
            oracle.append(item)
    ceiling = np.array(oracle)
    for method in outcomes[0]:
        if np.any(np.array([row[method] for row in outcomes]) > ceiling):
            raise AssertionError(f"{method} exceeded hindsight in a paired world")
    champion = np.array([row[selected] for row in outcomes])
    proposed = np.array([row["exact_two_query"] for row in outcomes])
    return {
        "replayed_outcomes_and_comparator": True,
        "first_run_seconds": summary["runtime_seconds"], "replay_seconds": replay_summary["runtime_seconds"],
        "headroom_pp": float(100 * np.mean(ceiling - champion)),
        "hindsight_coverage_pct": float(100 * ceiling.mean()),
        "paired_trials": int(ceiling.size),
        "newly_certified_by_exact": int(np.count_nonzero(proposed > champion)),
        "newly_certified_by_comparator": int(np.count_nonzero(champion > proposed)),
        "total_coverage_pct": {method: 100 * value for method, value in summary["coverage"].items()},
        "outcome_sha256": sha256_file(location / "holdout_outcomes.json"),
    }, oracle


def matched_audit(location, replay):
    design = location / "design.json"
    if sha256_file(design) != sha256_file(replay / "design.json"):
        raise AssertionError("matched design changed")
    first = json.loads((location / "scores.json").read_text(encoding="utf-8"))
    second = json.loads((replay / "scores.json").read_text(encoding="utf-8"))
    for rows in (first, second):
        for row in rows:
            del row["runtime_seconds"]
            for design in row["designs"].values():
                design.pop("combined_scoring_seconds", None)
    if first != second:
        raise AssertionError("matched-scoring substantive outputs changed")
    rng = np.random.default_rng(BOOTSTRAP_SEED + 1)
    detail = {}
    for source in ("FCID", "Guan61"):
        cases = [row for row in first if row["source"] == source]
        groups = sorted({row["group"] for row in cases})
        members = [[index for index, row in enumerate(cases) if row["group"] == group] for group in groups]
        index = rng.integers(len(groups), size=(5000, len(groups)))
        sizes = np.array([len(group) for group in members])[index].sum(axis=1)

        def summarize(values):
            values = np.array(values)
            totals = np.array([values[group].sum() for group in members])
            draws = totals[index].sum(axis=1) / sizes
            return {"mean_pp": float(100 * values.mean()),
                    "exploratory_category_bootstrap_95_pp": (100 * np.quantile(draws, [.025, .975])).tolist()}

        designs = [row["designs"]["primary"] for row in cases]
        detail[source] = {
            "pairs": len(cases), "categories": len(groups),
            "exact_minus_matched_greedy": summarize([d["exact_coverage"] - d["greedy_coverage"] for d in designs]),
            "grid_full_policy_loss": {
                grid: summarize([d["grids"][grid]["full_loss"] for d in designs]) for grid in ["5", "9", "17"]
            },
        }
    return {"replayed_substantive_scores": True, "exploratory_intervals": detail}


def run(root):
    started = perf_counter()
    confirm, oracle = confirmation_audit(root / "fcid-confirmation", root / "replay" / "fcid-confirmation")
    matched = matched_audit(root / "matched", root / "replay" / "matched")
    headroom = root / "headroom"
    headroom_replay = root / "replay" / "headroom"
    for file in ("design.json", "outcomes.json"):
        if sha256_file(headroom / file) != sha256_file(headroom_replay / file):
            raise AssertionError(f"Guan development headroom replay mismatch in {file}")
    with gzip.open(root / "fcid-hindsight.json.gz", mode="xt", encoding="utf-8") as handle:
        json.dump(oracle, handle)
    dump(root / "verification.json", {
        "fcid_confirmation": confirm, "matched": matched,
        "development_headroom_replayed": True, "runtime_seconds": perf_counter() - started,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
