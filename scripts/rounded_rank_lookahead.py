"""Matched two-query finite-tree lookahead for rounded rank disclosures."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

from catboost import CatBoostRegressor
import numpy as np

import rounded_rank_development as pilot
from audit_fcid_two_query import dump
from food_carbon_cert.certification import Decision
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26.preflight import generate_factor_world


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/current/rounded-rank-development"
METHODS = ("uniform_greedy", "learned_greedy", "uniform_lookahead", "learned_lookahead", "hindsight")
RESERVE_SEEDS = tuple(range(29210, 29234))
BOOTSTRAP_SEED = 29253
MIN_GAIN_PP = .25


def receipt():
    base = pilot.full.pilot.read(SOURCE / "design.json")
    inputs = pilot.full.pilot.read(SOURCE / "inputs.json")
    for name, digest in base["code_sha256"].items():
        if sha256_file(Path(__file__).with_name(name)) != digest:
            raise ValueError(f"rounded verifier or policy changed: {name}")
    if sha256_file(SOURCE / "ordered_rank_share_model.cbm") != inputs["model_sha256"]:
        raise ValueError("trained model changed")
    _, _, dev, reserve = pilot.full.register()
    development = dev[:pilot.PAIRS]
    if pilot.full.pilot.pair_ids(development) != base["pair_ids"]:
        raise ValueError("development pairs changed")
    config = {
        "code_sha256": sha256_file(Path(__file__)),
        "parent_design_sha256": sha256_file(SOURCE / "design.json"),
        "parent_predictions_sha256": sha256_file(SOURCE / "inputs.json"),
        "parent_outcomes_sha256": sha256_file(SOURCE / "outcomes.json"),
        "model_sha256": inputs["model_sha256"], "methods": METHODS,
        "development_pairs": base["pair_ids"], "development_worlds": base["seed_worlds"],
        "reserve_pairs": pilot.full.pilot.pair_ids(reserve), "reserve_worlds": RESERVE_SEEDS,
        "stopping": "all policies stop when certified, out of budget, or no informative legal action remains",
        "scoring": "maximize terminal certification probability, then minimize expected interval width",
        "worlds": "paired recipes and factor worlds; nine midpoint factor scoring nodes; exact factor reveals",
        "inference": {"seed": BOOTSTRAP_SEED, "replicates": 5000,
                      "cluster_axes": ["food category", "shared factor world"]},
        "reserve_rule": "development-selected lookahead must improve over strongest greedy by >= 0.25 pp, with paired lower CI > 0",
    }
    return config, development, reserve, inputs


class Lookahead:
    def __init__(self, engine):
        self.engine = engine

    @lru_cache(maxsize=8192)
    def transitions(self, state, learned):
        _, _, points = self.engine.geometry(state)
        return [(action, [(self.engine.apply(state, action, answer), weight) for answer, weight in law])
                for action in self.engine.candidates(state)
                if (law := self.engine.law(action, points, learned))]

    @lru_cache(maxsize=8192)
    def one_step(self, state, learned):
        decision, width, _, _ = self.engine.value(state)
        if decision is not Decision.ABSTAIN:
            return 1., width
        scores = [(action, *self.expected(children)) for action, children in self.transitions(state, learned)]
        selected = self.best(scores)
        return selected[1:] if selected is not None else (0., width)

    def expected(self, children):
        cert, width = 0., 0.
        for state, weight in children:
            decision, gap, _, _ = self.engine.value(state)
            cert += weight * (decision is not Decision.ABSTAIN)
            width += weight * gap
        return cert, width

    @staticmethod
    def best(scores):
        if not scores:
            return None
        high = max(row[1] for row in scores)
        return min((r for r in scores if high - r[1] < 1e-12), key=lambda r: (r[2], r[0]))

    def first(self, learned):
        if self.engine.value(())[0] is not Decision.ABSTAIN:
            return None
        scores = []
        for action, children in self.transitions((), learned):
            probability, width = 0., 0.
            for state, weight in children:
                child_value, child_width = self.one_step(state, learned)
                probability += weight * child_value
                width += weight * child_width
            scores.append((action, probability, width))
        best = self.best(scores)
        return best[0] if best is not None else None


def pair_worker(task):
    state, shares, predictions, worlds = task
    engine = pilot.Pair(state, shares, predictions)
    scorer = Lookahead(engine)
    first = scorer.first(False), scorer.first(True)
    scorer.one_step.cache_clear()
    scorer.transitions.cache_clear()
    policies = ({}, {}, {(): first[0]}, {(): first[1]})
    rows = []
    for world in worlds:
        values = [engine.greedy(world, i % 2 == 1, decisions) for i, decisions in enumerate(policies)]
        upper = engine.hindsight(world)
        if any(value[0] > upper[0] for value in values):
            raise AssertionError("policy exceeded hindsight coverage")
        rows.append([*values, upper])
    return {"pair": [f.recipe_id for f in engine.foods],
            "first_queries": [d.get(()) for d in policies], "results": rows}


def tasks(cases, seeds, known_predictions):
    shares = pilot.full.masses([f for _, _, state in cases for f in (state.food_a, state.food_b)])
    boxes = {key: box for _, _, state in cases for key, box in state.factor_intervals.items()}
    worlds = [generate_factor_world(boxes, seed) for seed in seeds]
    model = None
    if known_predictions is None:
        model = CatBoostRegressor().load_model(str(SOURCE / "ordered_rank_share_model.cbm"))
    result = []
    for i, (_, _, state) in enumerate(cases):
        foods = tuple(pilot.full.disclose(f, shares[f.recipe_id], pilot.REGIME)
                      for f in (state.food_a, state.food_b))
        ranks = [(side, rank) for side, f in enumerate(foods)
                 for rank in range(1, len(f.factor_keys) + 1)]
        if model is not None:
            predicted = model.predict([pilot.full.features(replace(foods[side], selected_rank=rank))
                                      for side, rank in ranks])
        else:
            predicted = known_predictions[i]
        result.append((replace(state, food_a=foods[0], food_b=foods[1]),
                       {f.recipe_id: shares[f.recipe_id] for f in foods},
                       dict(zip(ranks, predicted, strict=True)), worlds))
    return result


def statistics(cases, rows, challenger=None, comparator=None):
    values = np.asarray([r["results"] for r in rows])
    coverage = 100 * values[..., 0].mean(axis=(0, 1))
    queries = values[..., 1].mean(axis=(0, 1))
    names = [category for _, category, _ in cases]
    groups = [[i for i, entry in enumerate(names) if entry == key] for key in sorted(set(names))]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    category_draws = rng.integers(len(groups), size=(5000, len(groups)))
    world_draws = rng.integers(values.shape[1], size=(5000, values.shape[1]))
    totals = np.array([len(g) for g in groups])[category_draws].sum(axis=1)

    def contrast(a, b):
        observed = values[:, :, a] - values[:, :, b]
        group_sums = np.array([observed[g].sum(axis=0) for g in groups])
        combined = group_sums[category_draws].sum(axis=1)
        draws = combined[np.arange(len(category_draws))[:, None], world_draws].mean(axis=1) / totals[:, None]
        interval = np.quantile(draws * [100, 1], [.025, .975], axis=0)
        return {"coverage_gain_pp": float(100 * observed[..., 0].mean()),
                "paired_95_ci_pp": interval[:, 0].tolist(),
                "mean_query_difference": float(observed[..., 1].mean()),
                "net_certificates": int(observed[..., 0].sum())}

    selected = int(np.argmax(coverage[2:4])) + 2 if challenger is None else METHODS.index(challenger)
    baseline = int(np.argmax(coverage[:2])) if comparator is None else METHODS.index(comparator)
    return {
        "pairs": len(rows), "worlds": values.shape[1], "category_groups": len(groups),
        "coverage_pct": dict(zip(METHODS, coverage.tolist(), strict=True)),
        "mean_queries": dict(zip(METHODS[:-1], queries[:-1].tolist(), strict=True)),
        "uniform_lookahead_vs_uniform_greedy": contrast(2, 0),
        "learned_lookahead_vs_learned_greedy": contrast(3, 1),
        "learned_vs_uniform_lookahead": contrast(3, 2),
        "lookahead_first_query_changes_from_learned_weights": sum(
            r["first_queries"][2] != r["first_queries"][3] for r in rows),
        "challenger": METHODS[selected], "baseline": METHODS[baseline],
        "challenger_vs_baseline": contrast(selected, baseline),
        "hindsight_vs_baseline": contrast(4, baseline),
    }


def evaluate(output, stage, cases, seeds, predictions, selection=None):
    start = perf_counter()
    work = tasks(cases, seeds, predictions)
    with multiprocessing.get_context("spawn").Pool(8) as pool:
        rows = []
        for result in pool.imap(pair_worker, work, chunksize=1):
            rows.append(result)
            if len(rows) % 8 == 0:
                print(f"{stage}: {len(rows)}/{len(cases)} pairs", flush=True)
    if stage == "development":
        old = pilot.full.pilot.read(SOURCE / "outcomes.json")
        for first, second in zip(rows, old, strict=True):
            if first["pair"] != second["recipe_ids"] or first["first_queries"][:2] != [
                    None if a is None else tuple(a) for a in second["first_queries"]]:
                raise AssertionError("development greedy choices changed")
            for new_world, old_world in zip(first["results"], second["results"], strict=True):
                if [list(v) for v in [*new_world[:2], new_world[-1]]] != old_world:
                    raise AssertionError("development greedy or hindsight result changed")
    summary = statistics(cases, rows, **(selection or {}))
    if stage == "development":
        comparison = summary["challenger_vs_baseline"]
        summary["release_reserve"] = (comparison["coverage_gain_pp"] >= MIN_GAIN_PP
                                      and comparison["paired_95_ci_pp"][0] > 0)
    summary["elapsed_seconds"] = perf_counter() - start
    dump(output / f"{stage}_outcomes.json", rows)
    dump(output / f"{stage}.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "development", "reserve"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config, development, reserve, inputs = receipt()
    registry = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        dump(registry, config)
        print(f"Froze {len(development)} development and {len(reserve)} reserve pairs.", flush=True)
    elif pilot.full.pilot.read(registry) != json.loads(json.dumps(config)):
        raise ValueError("experiment code, inputs or design changed")
    elif args.mode == "development":
        evaluate(args.output, args.mode, development, config["development_worlds"], inputs["predictions"])
    else:
        primary = pilot.full.pilot.read(args.output / "development.json")
        if not primary["release_reserve"]:
            raise SystemExit("Reserve remains closed. The fixed development criterion was unmet.")
        evaluate(args.output, args.mode, reserve, RESERVE_SEEDS, None,
                 {key: primary[key] for key in ("challenger", "baseline")})
