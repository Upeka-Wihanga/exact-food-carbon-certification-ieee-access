"""Development ceiling for selectable, nearest-ten-point share disclosures."""

from argparse import ArgumentParser
from dataclasses import replace
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from itertools import product
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

from catboost import CatBoostRegressor
import numpy as np
from scipy.optimize import linprog

import learn_full_share as full
from audit_fcid_two_query import dump
from food_carbon_cert.certification import Decision, calculate_robust_bounds, classify_bounds
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import StartingShareRegime
from food_carbon_cert.stage26.preflight import generate_factor_world
from food_carbon_cert.uncertainty import FactorInterval
from rounded_rank_geometry import rounded_polytope_vertices


PAIRS = 40
SEEDS = tuple(range(29001, 29013))
STEP = Decimal(".1")
HALF = STEP / 2
REGIME = StartingShareRegime.PLUS_MINUS_5PP
PLAN_SIGMA = .22
METHODS = ("uniform_greedy", "learned_greedy", "hindsight")


def rank_bin(value):
    return int((value / STEP).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def bin_interval(index):
    center = STEP * index
    return max(Decimal(0), center - HALF), min(Decimal(1), center + HALF)


@lru_cache(maxsize=4096)
def vertices(count, constraints):
    return rounded_polytope_vertices(count, constraints)


class Pair:
    """Canonical two-query state with share interval and factor observations."""

    def __init__(self, state, shares, predictions):
        self.foods = state.food_a, state.food_b
        self.shares = tuple(shares[f.recipe_id] for f in self.foods)
        self.initial = tuple(((f.selected_rank, f.share_interval.lower, f.share_interval.upper),)
                             for f in self.foods)
        self.intervals = state.factor_intervals
        self.predictions = predictions
        self.actions = (
            *((0, side, rank) for side, food in enumerate(self.foods)
              for rank in range(1, len(food.factor_keys) + 1) if rank != food.selected_rank),
            *((1, key, 0) for key, box in sorted(self.intervals.items()) if box.lower < box.upper),
        )
        self.margin = max(1e-12, 1e-11 * max(box.upper for box in self.intervals.values()))
        self.cache = {}

    def geometry(self, evidence):
        constraints = [list(r) for r in self.initial]
        factors = dict(self.intervals)
        for (kind, key, rank), value in evidence:
            if kind == 0:
                constraints[key].append((rank, *bin_interval(value)))
            else:
                factors[key] = FactorInterval(value, value)
        points = tuple(vertices(len(food.factor_keys), tuple(sorted(rows)))
                       for food, rows in zip(self.foods, constraints, strict=True))
        return constraints, factors, points

    def value(self, evidence):
        if evidence not in self.cache:
            _, factors, (a, b) = self.geometry(evidence)
            bounds = calculate_robust_bounds(a, self.foods[0].factor_keys,
                                             b, self.foods[1].factor_keys, factors)
            decision = classify_bounds(bounds.lower, bounds.upper,
                                       tolerance=max(self.margin, bounds.roundoff_margin))
            self.cache[evidence] = (decision, bounds.upper - bounds.lower, bounds.lower, bounds.upper)
        return self.cache[evidence]

    def apply(self, evidence, action, answer):
        if any(item[0] == action for item in evidence):
            raise AssertionError("repeated query")
        if len(evidence) >= 2:
            raise AssertionError("two-query cost exceeded")
        return tuple(sorted((*evidence, (action, answer))))

    def candidates(self, evidence):
        used = {action for action, _ in evidence}
        return [action for action in self.actions if action not in used]

    def law(self, action, points, learned):
        kind, key, rank = action
        if kind == 1:
            factor = self.intervals[key]
            return [(factor.lower + (factor.upper - factor.lower) * (j + .5) / 9, 1/9)
                    for j in range(9)]
        column = points[key][:, rank - 1]
        lo, hi = max(0., float(column.min())), min(1., float(column.max()))
        if hi - lo <= 1e-12:
            return []
        food = self.foods[key]
        model_food = replace(food, selected_rank=rank)
        origin, end = map(float, full.support(model_food))
        answers = []
        for i in range(11):
            low, high = map(float, bin_interval(i))
            left, right = max(lo, low), min(hi, high)
            if right <= left + 1e-12:
                continue
            weight = right - left
            if learned:
                endpoints = np.clip((np.array([left, right]) - origin) / (end - origin), 0, 1)
                mass = full.density_parts(self.predictions[(key, rank)], PLAN_SIGMA, endpoints)[0]
                weight = float(mass[1] - mass[0])
            answers.append((i, weight))
        total = sum(weight for _, weight in answers)
        return [(value, weight / total) for value, weight in answers]

    def choose(self, evidence, learned):
        _, _, points = self.geometry(evidence)
        scores = []
        for action in self.candidates(evidence):
            law = self.law(action, points, learned)
            if not law:
                continue
            cert = width = 0.
            for answer, weight in law:
                result, gap, _, _ = self.value(self.apply(evidence, action, answer))
                cert += weight * (result != Decision.ABSTAIN)
                width += weight * gap
            scores.append((action, cert, width))
        if not scores:
            return None
        highest = max(row[1] for row in scores)
        return min((row for row in scores if highest - row[1] < 1e-12),
                   key=lambda row: (row[2], row[0]))[0]

    def actual(self, action, world):
        kind, key, rank = action
        return rank_bin(self.shares[key][rank - 1]) if kind == 0 else world[key]

    def safe(self, evidence, world):
        constraints, factors, _ = self.geometry(evidence)
        for actual, disclosed in zip(self.shares, constraints, strict=True):
            if any(not lo - Decimal("1e-20") <= actual[rank - 1] <= hi + Decimal("1e-20")
                   for rank, lo, hi in disclosed):
                raise AssertionError("source share outside a disclosed interval")
        if any(not box.lower <= world[key] <= box.upper for key, box in factors.items()):
            raise AssertionError("latent factor outside its current box")
        truth = sum(float(share) * world[key] * sign for shares, food, sign in
                    zip(self.shares, self.foods, (1, -1), strict=True)
                    for share, key in zip(shares, food.factor_keys, strict=True))
        decision, _, low, high = self.value(evidence)
        if not low - self.margin <= truth <= high + self.margin:
            raise AssertionError((low, truth, high))
        if (decision is Decision.A_LOWER and truth >= 0) or (decision is Decision.B_LOWER and truth <= 0):
            raise AssertionError("false direction")
        return int(decision is not Decision.ABSTAIN), len(evidence)

    def greedy(self, world, learned, decisions):
        state = ()
        while len(state) < 2 and self.value(state)[0] is Decision.ABSTAIN:
            if state not in decisions:
                decisions[state] = self.choose(state, learned)
            action = decisions[state]
            if action is None:
                break
            state = self.apply(state, action, self.actual(action, world))
        return self.safe(state, world)

    def hindsight(self, world):
        if self.value(())[0] is not Decision.ABSTAIN:
            return self.safe((), world)
        first_states = [self.apply((), a, self.actual(a, world)) for a in self.actions]
        for state in first_states:
            if self.value(state)[0] is not Decision.ABSTAIN:
                return self.safe(state, world)
        for state in first_states:
            for a in self.candidates(state):
                expanded = self.apply(state, a, self.actual(a, world))
                if self.value(expanded)[0] is not Decision.ABSTAIN:
                    return self.safe(expanded, world)
        return self.safe((), world)


def lp_check(points, constraints, vector):
    n = len(vector)
    ordering = np.eye(n, k=1) - np.eye(n)
    bounds = [(0, None)] * n
    for rank, lo, hi in constraints:
        bounds[rank - 1] = float(lo), float(hi)
    for sign in (-1, 1):
        independent = linprog(sign * vector, A_ub=ordering[:-1], b_ub=np.zeros(n-1),
                              A_eq=[np.ones(n)], b_eq=[1], bounds=bounds, method="highs")
        if not independent.success or not np.isclose(independent.fun, min(points @ (sign * vector)),
                                                     atol=2e-9, rtol=0):
            raise AssertionError("rank geometry differs from independent LP")


def pair_task(task):
    pair, shares, predictions, worlds = task
    engine = Pair(pair, shares, predictions)
    decisions = ({}, {})
    results = []
    for world in worlds:
        values = [engine.greedy(world, i == 1, decisions[i]) for i in range(2)]
        oracle = engine.hindsight(world)
        if oracle[0] < max(v[0] for v in values):
            raise AssertionError("hindsight failed to dominate")
        results.append([*values, oracle])
    # Probe starting and maximally revealed geometries at a shared factor world.
    representative = ()
    share_actions = [a for a in engine.actions if a[0] == 0]
    for a in share_actions[:2]:
        representative = engine.apply(representative, a, engine.actual(a, worlds[0]))
    for evidence in ((), representative):
        ranges, _, points = engine.geometry(evidence)
        for food, constraints, matrix in zip(engine.foods, ranges, points, strict=True):
            lp_check(matrix, constraints, np.array([worlds[0][k] for k in food.factor_keys]))
    return {"recipe_ids": [f.recipe_id for f in engine.foods], "actions": len(engine.actions),
            "results": results, "first_queries": [d.get(()) for d in decisions], "lp_checks": 8}


def setup(out):
    previous, known, development, _ = full.register()
    cases = development[:PAIRS]
    fitting = [known[code] for code in previous["training_ids"]]
    protocol = {
        "code_sha256": {p.name: sha256_file(p) for p in
                        (Path(__file__), Path(__file__).with_name("rounded_rank_geometry.py"))},
        "previous_recipe_design_sha256": sha256_file(full.PRIOR), "methods": METHODS,
        "pair_ids": full.pilot.pair_ids(cases), "training_recipe_count": len(fitting), "seed_worlds": SEEDS,
        "share_query": "any undisclosed rank, nearest 10 percentage points, ties round up",
        "initial_disclosure": "previous rank disclosed to nearest 10 percentage points",
        "factor_query": "exact factor, nine midpoint scoring nodes, shared across foods",
        "budget": 2, "cost_per_query": 1, "minimum_headroom_pp_for_five_pp_test": 5,
        "scope": "development only; prior reserve excluded",
    }
    out.mkdir(parents=True)
    dump(out / "design.json", protocol)
    fitting_shares = full.masses(fitting)
    records = [(replace(food, selected_rank=rank), share)
               for food in fitting for rank, share in enumerate(fitting_shares[food.recipe_id], 1)]
    X = [full.features(food) for food, _ in records]
    y = [full.normalized(food, value) for food, value in records]
    model = CatBoostRegressor(iterations=200, depth=3, learning_rate=.04, task_type="GPU",
                              devices="0", random_seed=full.pilot.SPLIT_SEED, verbose=False,
                              cat_features=list(range(full.pilot.CATEGORIES)), thread_count=1,
                              allow_writing_files=False)
    start = perf_counter()
    model.fit(X, y)
    model.save_model(str(out / "ordered_rank_share_model.cbm"))
    elapsed = perf_counter() - start
    print(f"GPU training complete on {len(y)} rank observations in {elapsed:.2f}s", flush=True)
    evaluation_foods = [f for _, _, state in cases for f in (state.food_a, state.food_b)]
    shares = full.masses(evaluation_foods)
    factor_boxes = {key: box for _, _, state in cases for key, box in state.factor_intervals.items()}
    worlds = [generate_factor_world(factor_boxes, seed) for seed in SEEDS]
    tasks = []
    for _, _, old in cases:
        a, b = (full.disclose(food, shares[food.recipe_id], REGIME) for food in (old.food_a, old.food_b))
        pair = replace(old, food_a=a, food_b=b)
        ranks = [(i, rank) for i, food in enumerate((a, b)) for rank in range(1, len(food.factor_keys)+1)]
        predictions = model.predict([full.features(replace((a, b)[i], selected_rank=rank))
                                     for i, rank in ranks])
        tasks.append((pair, {f.recipe_id: shares[f.recipe_id] for f in (a, b)},
                      dict(zip(ranks, predictions, strict=True)),
                      [{key: w[key] for key in pair.factor_intervals} for w in worlds]))
    dump(out / "inputs.json", {"gpu_fit_seconds": elapsed, "gpu_rank_observations": len(y),
                               "model_sha256": sha256_file(out / "ordered_rank_share_model.cbm"),
                               "predictions": [[float(task[2][key]) for key in task[2]] for task in tasks]})
    return tasks


def finish(out, tasks):
    start = perf_counter()
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        outcomes = []
        for result in pool.imap(pair_task, tasks, chunksize=1):
            outcomes.append(result)
            if len(outcomes) % 8 == 0:
                print(f"CPU benchmark: {len(outcomes)}/{len(tasks)} pairs", flush=True)
    data = np.asarray([row["results"] for row in outcomes])
    coverage = np.mean(data[..., 0], axis=(0, 1)) * 100
    queries = np.mean(data[..., 1], axis=(0, 1))
    strongest = int(np.argmax(coverage[:2]))
    summary = {
        "coverage_pct": dict(zip(METHODS, coverage.tolist(), strict=True)),
        "queries": dict(zip(METHODS[:2], queries[:2].tolist(), strict=True)),
        "stronger_greedy_on_development": METHODS[strongest],
        "hindsight_headroom_pp": float(coverage[2] - coverage[strongest]),
        "hindsight_headroom_over_uniform_greedy_pp": float(coverage[2] - coverage[0]),
        "learned_minus_uniform_pp": float(coverage[1] - coverage[0]),
        "first_query_changes": sum(r["first_queries"][0] != r["first_queries"][1] for r in outcomes),
        "pairs": len(outcomes), "worlds": len(SEEDS),
        "independent_lp_objective_checks": sum(r["lp_checks"] for r in outcomes),
        "cpu_seconds": perf_counter() - start,
    }
    dump(out / "outcomes.json", outcomes)
    dump(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    destination = parser.parse_args().output
    finish(destination, setup(destination))
