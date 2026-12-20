"""Development-only headroom check for the precision of requested rounded shares."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from decimal import Decimal
from itertools import chain
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import numpy as np

import rounded_rank_lookahead as prior

pilot = prior.pilot
ROOT = prior.ROOT
BASE = ROOT / "results/current"
OUTPUT = BASE / "rounded-precision-headroom"
INPUTS = (BASE / "rounded-rank-lookahead", BASE / "rounded-lookahead-replication-verified")
STEPS = (10, 5, 20)
SEED = 20261129
DRAWS = 5000
METHODS = ("uniform_greedy", "learned_greedy", "best_fixed_first_clairvoyant_followup",
           "hindsight")


class PrecisionPair(pilot.Pair):
    def law(self, action, points, learned):
        kind, side, rank = action
        if kind == 1:
            return super().law(action, points, learned)
        column = points[side][:, rank - 1]
        lo, hi = max(0., float(column.min())), min(1., float(column.max()))
        if hi - lo <= 1e-12:
            return []
        origin, end = map(float, pilot.full.support(replace(self.foods[side], selected_rank=rank)))
        bins = []
        for i in range(int(1 / pilot.STEP) + 1):
            low, high = map(float, pilot.bin_interval(i))
            left, right = max(lo, low), min(hi, high)
            if right <= left + 1e-12:
                continue
            weight = right - left
            if learned:
                endpoints = np.clip((np.array([left, right]) - origin) / (end - origin), 0, 1)
                mass = pilot.full.density_parts(self.predictions[(side, rank)], pilot.PLAN_SIGMA, endpoints)[0]
                weight = float(mass[1] - mass[0])
            bins.append((i, weight))
        total = sum(weight for _, weight in bins)
        return [(i, weight / total) for i, weight in bins]


def worker(task):
    state, shares, predictions, worlds = task
    outcomes = {}
    for step in STEPS:
        # Each process owns its rounding settings, while the initial intervals were
        # built separately at the fixed ten-point starting precision.
        pilot.STEP = Decimal(step) / 100
        pilot.HALF = pilot.STEP / 2
        engine = PrecisionPair(state, shares, predictions)
        choices = ({}, {})
        policy_rows, options, capacities = [], [], []
        action_paths = Counter()
        for world in worlds:
            policies = [engine.greedy(world, learned, decisions)
                        for learned, decisions in enumerate(choices)]
            feasible = []
            if engine.safe((), world)[0]:
                feasible = [1] * len(engine.actions)
                h = (1, 0)
            else:
                first_states = [engine.apply((), a, engine.actual(a, world)) for a in engine.actions]
                for first in first_states:
                    result = engine.safe(first, world)
                    if not result[0]:
                        for second in engine.candidates(first):
                            terminal = engine.apply(first, second, engine.actual(second, world))
                            result = engine.safe(terminal, world)
                            if result[0]:
                                action_paths[''.join('S' if a[0] == 0 else 'F' for a, _ in terminal)] += 1
                                break
                    feasible.append(result[1] if result[0] else 0)
                possible = [cost for cost in feasible if cost]
                h = (int(bool(possible)), min(possible, default=0))
            if any(outcome[0] > h[0] for outcome in policies):
                raise AssertionError("policy exceeds hindsight")
            policy_rows.append(policies)
            options.append([int(cost > 0) for cost in feasible])
            capacities.append(h)
        best = int(np.argmax(np.asarray(options).sum(axis=0)))
        fixed = [row[best] for row in options]
        outcomes[str(step)] = {"greedy": policy_rows, "hindsight": capacities,
                               "fixed_first_ceiling": fixed, "fixed_first_action": engine.actions[best],
                               "first_actions": [d.get(()) for d in choices],
                               "successful_two_query_paths_counted": dict(action_paths)}
    return {"pair": [food.recipe_id for food in engine.foods], "precisions": outcomes}


def protocol():
    initial, first, reserve, frozen = prior.receipt()
    _, _, development, _ = pilot.full.register()
    cases = (first, development[len(first):])
    docs = [pilot.full.pilot.read(path / "design.json") for path in INPUTS]
    worlds = (initial["development_worlds"], docs[1]["factor_seeds"])
    ids = pilot.full.pilot.pair_ids
    if len(cases[1]) != 60 or ids(cases[1]) != docs[1]["pair_ids"]:
        raise ValueError("replication identities changed")
    all_ids = list(chain.from_iterable(ids(development)))
    if len(all_ids) != len(set(all_ids)) or set(all_ids).intersection(chain.from_iterable(ids(reserve))):
        raise ValueError("development identities overlap")
    paths = [Path(__file__), Path(prior.__file__), Path(pilot.__file__), pilot.full.PRIOR,
             prior.SOURCE / "ordered_rank_share_model.cbm", prior.SOURCE / "inputs.json",
             INPUTS[0] / "design.json", INPUTS[0] / "development_outcomes.json",
             INPUTS[1] / "design.json", INPUTS[1] / "replication_outcomes.json"]
    design = {"scope": "existing 40- and 60-pair FCID development cohorts; each uses its saved 12 worlds",
              "worlds": worlds, "pairs": [ids(group) for group in cases],
              "categories": [[g for _,g,_ in group] for group in cases],
              "reserve_pairs_evaluated": 0, "rounding_steps_pp": STEPS, "initial_rounding_pp": 10,
              "methods": METHODS, "budget": 2, "unit_cost": 1, "factor_nodes": 9,
              "headroom_threshold_pp": 5, "decision_rule": "hindsight minus strongest frozen greedy must reach 5 pp on both splits; fixed-first ceiling provides a tighter diagnostic",
              "bootstrap": {"seed": SEED, "replicates": DRAWS, "axes": ["category","shared factor world"]},
              "hashes": {p.resolve().relative_to(ROOT).as_posix(): pilot.sha256_file(p) for p in paths}}
    return json.loads(json.dumps(design)), cases, frozen


def summarize(rows, categories, step):
    selected = [row["precisions"][str(step)] for row in rows]
    greedy = np.asarray([row["greedy"] for row in selected])
    cap = np.asarray([row["hindsight"] for row in selected])
    fixed = np.asarray([row["fixed_first_ceiling"] for row in selected])
    values = np.concatenate((greedy[..., 0], fixed[..., None], cap[..., :1]), axis=2)
    coverage = 100 * values.mean(axis=(0, 1))
    baseline = int(np.argmax(coverage[:2]))
    groups = [np.where(np.array(categories) == g)[0] for g in sorted(set(categories))]
    rng = np.random.default_rng(SEED)
    groups_drawn = rng.integers(len(groups), size=(DRAWS, len(groups)))
    worlds_drawn = rng.integers(values.shape[1], size=(DRAWS, values.shape[1]))
    deltas = 100 * (values[:, :, 2:] - values[:, :, baseline, None])
    sums = np.array([deltas[g].sum(axis=0) for g in groups])[groups_drawn].sum(axis=1)
    sizes = np.array([len(g) for g in groups])[groups_drawn].sum(axis=1)
    means = sums[np.arange(DRAWS)[:, None], worlds_drawn].mean(axis=1) / sizes[:, None]
    return {"trials": int(cap[..., 0].size), "coverage_pct": dict(zip(METHODS, coverage.tolist())),
            "stronger_greedy": METHODS[baseline], "mean_queries": greedy[..., 1].mean(axis=(0,1)).tolist(),
            "headroom_pp": dict(zip(METHODS[2:],(coverage[2:] - coverage[baseline]).tolist())),
            "paired_bootstrap95_pp": dict(zip(METHODS[2:],np.quantile(means,[.025,.975],axis=0).T.tolist()))}


def run(output, design, cohorts, frozen):
    start = perf_counter()
    benchmark = {}
    for i,(cohort, worlds) in enumerate(zip(cohorts, design["worlds"], strict=True)):
        tasks = prior.tasks(cohort, worlds, frozen["predictions"] if i == 0 else None)
        with multiprocessing.get_context("spawn").Pool(8) as pool:
            rows = []
            for row in pool.imap(worker, tasks, chunksize=1):
                rows.append(row)
                if len(rows) % 10 == 0:
                    print(f"Development split {i+1}: {len(rows)}/{len(tasks)} pairs", flush=True)
        anchor_path = INPUTS[i] / ("development_outcomes.json" if i == 0 else "replication_outcomes.json")
        anchor = pilot.full.pilot.read(anchor_path)
        for row, old in zip(rows, anchor, strict=True):
            if row["pair"] != old["pair"]:
                raise AssertionError("ten-point anchor identity changed")
            observed = row["precisions"]["10"]
            if any([list(result) for result in [*g, h]] != [*reference[:2], reference[-1]]
                   for g,h,reference in zip(observed["greedy"], observed["hindsight"],old["results"],strict=True)):
                raise AssertionError(("ten-point anchor outcomes changed",row["pair"]))
        pilot.dump(output / f"split-{i+1}-outcomes.json", rows)
        benchmark[f"split-{i+1}"] = {str(step): summarize(rows, design["categories"][i], step) for step in STEPS}
    ready = [step for step in STEPS if all(
             group[str(step)]["headroom_pp"]["hindsight"] >= 5 for group in benchmark.values())]
    result = {"benchmark": benchmark, "precisions_meeting_both_headroom_checks": ready,
              "ten_point_anchor_matches": True, "reserve_pairs_evaluated": 0,
              "runtime_seconds": perf_counter()-start}
    pilot.dump(output / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register","run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    design, cohorts, frozen = protocol()
    file = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True, exist_ok=True)
        pilot.dump(file, design)
        print("Registered precision comparison on 40 and 60 development pairs.")
    else:
        if pilot.full.pilot.read(file) != design:
            raise ValueError("frozen design changed")
        run(args.output, design, cohorts, frozen)
