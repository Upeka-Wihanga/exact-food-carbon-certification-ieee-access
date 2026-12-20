"""Fit a full-share distribution, then condition it on rounded disclosure."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
from decimal import Decimal
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import ndtr

import learn_disclosure_prior as pilot
from audit_fcid_two_query import INPUTS, ROOT, dump, rows
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import FoodSide, StartingShareRegime
from food_carbon_cert.stage26.preflight import (
    exact_rank_feasible_interval, generate_factor_world, make_starting_share_disclosure,
)


REGIMES = (StartingShareRegime.PLUS_MINUS_1PP, StartingShareRegime.PLUS_MINUS_5PP)
SEEDS = pilot.WORLDS
PRIOR = ROOT / "results/current/learned-disclosure/design.json"
WIDTHS = (.08, .14, .22, .35)
UNIFORM_WEIGHT = .15
MIN_COVERAGE_GAIN_PP = .25


def register():
    prior = pilot.read(PRIOR)
    rebuilt, population, known, development = pilot.registry(True)
    if json.loads(json.dumps(rebuilt)) != prior:
        raise ValueError("earlier recipe split or source changed")
    by_pair = {tuple(ids): case for ids, case in zip(pilot.pair_ids(population), population, strict=True)}
    reserve = [by_pair[tuple(ids)] for ids in prior["reserved_pair_ids"]]
    protocol = {
        "prior_design_sha256": sha256_file(PRIOR), "code_sha256": sha256_file(Path(__file__)),
        "training_ids": prior["train_ids"], "validation_ids": prior["validation_ids"],
        "development_pairs": pilot.pair_ids(development),
        "reserve_pairs": prior["reserved_pair_ids"], "regimes": [r.value for r in REGIMES],
        "seeds": SEEDS, "target": "share normalized on order-only rank support",
        "features": "category and commodity IDs, count, rank and order-only geometry",
        "models": ["CPU ridge", "GPU CatBoost depths 3 and 5"],
        "distribution": "truncated Normal plus a uniform component on order-only support",
        "sigma_grid": WIDTHS, "uniform_weight": UNIFORM_WEIGHT,
        "model_selection": "minimum mean conditional half-interval validation log loss across regimes",
        "policy_advance_rule": {
            "primary_regime": REGIMES[1].value,
            "validation_log_loss_below_fixed": True,
            "development_log_loss_below_fixed": True,
            "coverage_gain_point_estimate_min_pp": MIN_COVERAGE_GAIN_PP,
            "development_coverage_interval_lower_limit_above_zero": True,
        },
    }
    return protocol, known, development, reserve


def masses(foods):
    """Load exact source shares only for the requested recipes."""
    keys = {f.recipe_id: f.factor_keys for f in foods}
    weights = defaultdict(lambda: defaultdict(Decimal))
    for row in rows(INPUTS[0]):
        code = row["Food_Code"]
        if code not in keys or row["Mod_Code"] != "0" or row["WWEIA_0510_IND"] != "1":
            continue
        if row["FCID_Code"] and row["Commodity_Weight"]:
            weight = Decimal(row["Commodity_Weight"])
            if weight > 0:
                weights[code][str(int(Decimal(row["FCID_Code"])))] += weight
    return {code: tuple(weights[code][key] / sum(weights[code].values()) for key in keys[code])
            for code in keys}


def support(food):
    return exact_rank_feasible_interval(len(food.factor_keys), food.selected_rank)


def features(food):
    lo, hi = support(food)
    n, rank = len(food.factor_keys), food.selected_rank
    return [food.recipe_id[:2], food.factor_keys[rank - 1], food.factor_keys[0],
            n, rank, float(lo), float(hi), float(hi - lo)]


def normalized(food, value):
    lo, hi = support(food)
    return float((value - lo) / (hi - lo))


def disclose(food, actual, regime):
    interval = make_starting_share_disclosure(
        ingredient_count=len(food.factor_keys), rank=food.selected_rank,
        latent_share=actual[food.selected_rank - 1], regime=regime,
    ).interval
    return replace(food, share_interval=interval)


def density_parts(location, scale, values):
    center = np.clip(location, 0, 1)
    norm = ndtr((1 - center) / scale) - ndtr(-center / scale)
    z = (values - center) / scale
    cdf = (1 - UNIFORM_WEIGHT) * (ndtr(z) - ndtr(-center / scale)) / norm + UNIFORM_WEIGHT * values
    pdf = ((1 - UNIFORM_WEIGHT) * np.exp(-.5 * z ** 2) /
           (np.sqrt(2 * np.pi) * scale * norm) + UNIFORM_WEIGHT)
    return cdf, pdf


def make_observations(foods, shares, regime):
    intervals = [disclose(food, shares[food.recipe_id], regime) for food in foods]
    lo = np.array([normalized(food, food.share_interval.lower) for food in intervals])
    hi = np.array([normalized(food, food.share_interval.upper) for food in intervals])
    true = np.array([normalized(food, shares[food.recipe_id][food.selected_rank - 1]) for food in foods])
    if np.any(true < lo - 1e-12) or np.any(true > hi + 1e-12):
        raise AssertionError("disclosure excludes the actual share")
    return intervals, lo, hi, true


def conditional(location, scale, lo, hi):
    cdf_lo = density_parts(location, scale, lo)[0]
    cdf_mid = density_parts(location, scale, (lo + hi) / 2)[0]
    cdf_hi = density_parts(location, scale, hi)[0]
    return np.divide(cdf_mid - cdf_lo, cdf_hi - cdf_lo,
                     out=np.full(len(lo), .5), where=hi > lo)


def metrics(location, scale, obs):
    _, lo, hi, actual = obs
    mask = hi > lo
    p = conditional(location, scale, lo, hi)
    labels = actual <= (lo + hi) / 2
    loss = pilot.prediction_metrics(labels[mask], p[mask])
    _, pdf = density_parts(location, scale, actual)
    return {"labeled_nonpoint_recipes": int(mask.sum()),
            "full_share_negative_log_density_normalized": float(-np.log(pdf).mean()),
            "conditional_half_log_loss": loss["log_loss"], "conditional_half_brier": loss["brier"],
            "uniform_half_log_loss": float(np.log(2))}


def train(out, protocol, known):
    from catboost import CatBoostRegressor

    tr, va = ([known[code] for code in protocol[key]] for key in ("training_ids", "validation_ids"))
    shares = masses(tr + va)
    y = np.array([normalized(f, shares[f.recipe_id][f.selected_rank - 1]) for f in tr])
    tx, vx = ([features(food) for food in foods] for foods in (tr, va))
    tokens = [sorted({row[i] for row in tx}) for i in range(pilot.CATEGORIES)]
    numeric = np.asarray([r[pilot.CATEGORIES:] for r in tx])
    scale = np.array([numeric.mean(axis=0), np.maximum(1e-8, numeric.std(axis=0))])
    matrix = pilot.encode(tx, tokens, scale)
    normal = matrix.T @ matrix
    penalty = np.eye(matrix.shape[1]) * 20
    penalty[0, 0] = 0
    coef = np.linalg.solve(normal + penalty, matrix.T @ y)
    candidates = {"cpu_ridge": {"coef": coef.tolist()}}
    predictions = {"cpu_ridge": pilot.encode(vx, tokens, scale) @ coef}
    for depth in (3, 5):
        model = CatBoostRegressor(iterations=250, depth=depth, learning_rate=.04, task_type="GPU",
                                  devices="0", random_seed=pilot.SPLIT_SEED, thread_count=1, verbose=False,
                                  cat_features=list(range(pilot.CATEGORIES)), allow_writing_files=False)
        start = perf_counter()
        model.fit(tx, y)
        elapsed = perf_counter() - start
        name = f"gpu_catboost_{depth}"
        file = out / f"{name}.cbm"
        model.save_model(str(file))
        candidates[name] = {"file": file.name, "sha256": sha256_file(file), "training_seconds": elapsed}
        predictions[name] = model.predict(vx)
    validation = {r.value: make_observations(va, shares, r) for r in REGIMES}
    ranked = []
    for name, pred in predictions.items():
        candidates[name]["validation"] = {}
        for sigma in WIDTHS:
            by_regime = {regime: metrics(pred, sigma, ob) for regime, ob in validation.items()}
            candidates[name]["validation"][str(sigma)] = by_regime
            ranked.append((float(np.mean([m["conditional_half_log_loss"] for m in by_regime.values()])),
                           name, sigma))
    loss, selected, sigma = min(ranked)
    result = {"selected": selected, "sigma": sigma, "validation_mean_log_loss": loss,
              "candidates": candidates, "tokens": tokens, "scale": scale.tolist(),
              "design_sha256": sha256_file(out / "design.json")}
    dump(out / "training.json", result)
    print(f"Froze {selected} with sigma {sigma}, validation log loss {loss:.6f}.", flush=True)


def predict(out, training, foods):
    selected = training["candidates"][training["selected"]]
    x = [features(f) for f in foods]
    if "coef" in selected:
        matrix = pilot.encode(x, training["tokens"], np.array(training["scale"]))
        return matrix @ np.array(selected["coef"])
    from catboost import CatBoostRegressor

    file = out / selected["file"]
    if sha256_file(file) != selected["sha256"]:
        raise ValueError("saved model changed")
    return CatBoostRegressor().load_model(str(file)).predict(x)


def evaluate(out, cases, label):
    training = pilot.read(out / "training.json")
    if training["design_sha256"] != sha256_file(out / "design.json"):
        raise ValueError("training receipt does not match design")
    foods = [food for _, _, state in cases for food in (state.food_a, state.food_b)]
    exact_shares = masses(foods)
    floating = {code: tuple(map(float, vector)) for code, vector in exact_shares.items()}
    location = predict(out, training, foods)
    factors = {key: bounds for _, _, state in cases for key, bounds in state.factor_intervals.items()}
    worlds = [generate_factor_world(factors, seed) for seed in SEEDS]
    report, evidence = {}, {}
    for regime in REGIMES:
        obs = make_observations(foods, exact_shares, regime)
        weights = conditional(location, training["sigma"], obs[1], obs[2])
        outcomes = []
        for i, (_, category, state) in enumerate(cases):
            a, b = obs[0][2*i:2*i+2]
            initial = replace(state, food_a=a, food_b=b)
            scenarios = list(pilot.benchmark.observations(initial, floating[a.recipe_id],
                                                           floating[b.recipe_id], worlds))
            p = {FoodSide.A: weights[2*i], FoodSide.B: weights[2*i+1]}
            methods = {name: pilot.policy_run(initial, scenarios, p if name == "learned_prior"
                                             else dict.fromkeys(p, .5), name) for name in pilot.METHODS}
            outcomes.append({"pair": [a.recipe_id, b.recipe_id], "category": category, "policies": methods})
            if (i + 1) % 25 == 0:
                print(f"{label} {regime.value}: {i + 1}/{len(cases)} pairs", flush=True)
        coverage, change = pilot.inference(outcomes)
        report[regime.value] = {"prediction": metrics(location, training["sigma"], obs),
                                "coverage_and_queries": coverage, "paired_policy_comparisons": change,
                                "first_choices_changed": sum(
                                    row["policies"]["fixed_prior"]["first"] != row["policies"]["learned_prior"]["first"]
                                    for row in outcomes)}
        evidence[regime.value] = outcomes
    summary = {"split": label, "pairs": len(cases), "worlds_per_pair": len(worlds),
               "trained_sha256": sha256_file(out / "training.json"), "results": report}
    if label == "development":
        primary = report[REGIMES[1].value]
        baseline_log_loss = float(np.log(2))
        predictive = primary["prediction"]["conditional_half_log_loss"] < baseline_log_loss
        validation = training["candidates"][training["selected"]]["validation"][str(training["sigma"])]
        paired = primary["paired_policy_comparisons"]["fixed_prior"]
        criteria = {
            "validation_prediction_better": validation[REGIMES[1].value]["conditional_half_log_loss"] < baseline_log_loss,
            "development_prediction_better": predictive,
            "development_coverage_gain_at_least_quarter_pp": paired["coverage_delta_pp"] >= MIN_COVERAGE_GAIN_PP,
            "development_coverage_interval_above_zero": paired["coverage_95_ci_pp"][0] > 0,
        }
        summary["reserve_release_criteria"] = criteria
        summary["reserve_released"] = all(criteria.values())
    with gzip.open(out / f"{label}_outcomes.json.gz", "xt", encoding="utf-8") as stream:
        json.dump(evidence, stream)
    dump(out / f"{label}.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "train", "development", "reserve"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol, known, development, reserve = register()
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        dump(receipt, protocol)
        print(f"Frozen design with {len(development)} development pairs and {len(reserve)} reserve pairs.")
    elif pilot.read(receipt) != json.loads(json.dumps(protocol)):
        raise ValueError("code or design changed after registration")
    elif args.mode == "train":
        train(args.output, protocol, known)
    elif args.mode == "development":
        evaluate(args.output, development, args.mode)
    elif pilot.read(args.output / "development.json")["reserve_released"]:
        evaluate(args.output, reserve, args.mode)
    else:
        raise SystemExit("Reserve remains closed. The development release criteria were unmet.")
