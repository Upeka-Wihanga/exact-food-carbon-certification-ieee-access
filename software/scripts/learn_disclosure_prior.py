"""Train and test a learned ingredient-share law without changing certification."""

from argparse import ArgumentParser
import gzip
from importlib.metadata import version
import itertools
import json
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent / "stage26"))
import benchmark_screened_policy as benchmark
from adaptivity_bound import Continuations
from audit_fcid_two_query import ROOT, dump
from fcid_coverage_confirmation import cached_continuation, pair_ids, recipe_shares
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import FoodSide, PolicyComputationCache, state_value
from food_carbon_cert.stage26.preflight import generate_factor_world
from matched_scoring_benchmark import fcid_states, ordered_actions, share_law
from two_query_reference import Reference

PAIR_LIMIT = 100
SPLIT_SEED = 28117
BOOTSTRAP_SEED = 28219
WORLDS = tuple(range(28150, 28182))
METHODS = ("fixed_prior", "learned_prior", "B4")
HISTORY = (
    ROOT / "results/current/coverage-followup/matched/design.json",
    ROOT / "results/current/coverage-followup/fcid-confirmation/design.json",
    ROOT / "results/current/screened-policy-benchmark/design.json",
)
CATEGORIES = 3
CPU_PENALTIES = (0.1, 1, 10, 100)
GPU_DEPTH = (3, 5)
GPU_ITERATIONS = 200


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def registry(gpu):
    matched, previous, screened = map(read, HISTORY)
    used = set(itertools.chain.from_iterable(
        [r["food_ids"] for r in matched["cases"] if r["source"] == "FCID"]
        + previous["development_ids"] + previous["heldout_ids"] + screened["pair_ids"]))
    population, _ = fcid_states(10_000)
    fresh = [case for case, ids in zip(population, pair_ids(population), strict=True)
             if used.isdisjoint(ids)]
    if len(fresh) <= PAIR_LIMIT:
        raise AssertionError("insufficient previously unused FCID pairs")
    test = fresh[:PAIR_LIMIT]
    reserved = fresh[PAIR_LIMIT:]
    test_signatures = {food.factor_keys for _, _, s in test for food in (s.food_a, s.food_b)}
    # Select known recipes only, and exclude any matching public ordered ingredient
    # signatures so exact duplicates with new food IDs cannot straddle splits.
    known = {}
    for _, _, state in population:
        for food in (state.food_a, state.food_b):
            if food.recipe_id in used and food.factor_keys not in test_signatures:
                known[food.recipe_id] = food
    groups = sorted({food.factor_keys for food in known.values()})
    random.Random(SPLIT_SEED).shuffle(groups)
    cutoff = len(groups) // 5
    validate_groups = set(groups[:cutoff])
    train = sorted(key for key, food in known.items() if food.factor_keys not in validate_groups)
    validation = sorted(set(known) - set(train))
    inputs = screened["input_sha256"] | {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in HISTORY}
    if any(sha256_file(ROOT / name) != digest for name, digest in inputs.items()):
        raise AssertionError("input digest mismatch")
    code = sorted((ROOT / "scripts/stage26").glob("*.py")) + [Path(__file__).resolve()]
    code += sorted((ROOT / "src/food_carbon_cert").rglob("*.py"))
    protocol = {
        "train_ids": train, "validation_ids": validation, "test_pair_ids": pair_ids(test),
        "test_categories": [category for _, category, _ in test],
        "reserved_pair_ids": pair_ids(reserved), "split_seed": SPLIT_SEED, "worlds": WORLDS,
        "bootstrap_seed": BOOTSTRAP_SEED, "gpu_candidate": gpu,
        "gpu_library": f"CatBoost {version('catboost')}" if gpu else None,
        "cpu_l2_penalties": CPU_PENALTIES, "gpu_depths": GPU_DEPTH if gpu else (),
        "gpu_iterations": GPU_ITERATIONS if gpu else 0,
        "gpu_learning_rate": .04 if gpu else None,
        "target": "actual share falls in the lower half of its public initial feasible interval",
        "selection": "lowest validation log loss among CPU and GPU feature models",
        "policies": METHODS, "scores": ["binary log loss", "Brier loss", "terminal coverage",
                                      "mean queries", "first action disagreement"],
        "finite_scoring_support": "quarter and three-quarter points, common across fixed and learned prior",
        "input_sha256": inputs, "code_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in code},
    }
    test_codes = set(itertools.chain.from_iterable(protocol["test_pair_ids"]))
    if len(test_codes) != 2 * PAIR_LIMIT or test_codes.intersection(train + validation):
        raise AssertionError("non-disjoint recipe split")
    return protocol, population, known, test


def features(food):
    """Public features only. Share bounds follow the starting rounded disclosure."""
    lo, hi = float(food.share_interval.lower), float(food.share_interval.upper)
    count, rank = len(food.factor_keys), food.selected_rank
    return [food.recipe_id[:2], food.factor_keys[rank - 1], food.factor_keys[0],
            count, rank, (lo + hi) / 2, hi - lo, (lo + hi) * rank / 2]


def labels(codes, known, shares):
    rows = []
    for code in codes:
        food = known[code]
        if food.share_interval.is_point:
            continue
        actual = shares[code][food.selected_rank - 1]
        if not food.share_interval.contains(actual):
            raise AssertionError(f"{code} actual share is outside public interval")
        midpoint = float((food.share_interval.lower + food.share_interval.upper) / 2)
        rows.append((code, int(actual <= midpoint)))
    return rows


def encode(rows, tokens, scale):
    numeric = (np.array([row[CATEGORIES:] for row in rows]) - scale[0]) / scale[1]
    blocks = [np.ones((len(rows), 1)), numeric]
    for j, options in enumerate(tokens):
        blocks.append(np.asarray([[row[j] == value for value in options] for row in rows], dtype=float))
    return np.column_stack(blocks)


def fit_logit(matrix, target, penalty):
    def objective(coef):
        logits = matrix @ coef
        regularized = coef.copy()
        regularized[0] = 0
        loss = (np.logaddexp(0, logits) - target * logits).sum()
        return loss + penalty * (regularized @ regularized) / 2, (
            matrix.T @ (expit(logits) - target) + penalty * regularized)

    result = minimize(objective, np.zeros(matrix.shape[1]), method="L-BFGS-B", jac=True,
                      options={"maxiter": 1000})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def probabilities(prob):
    return np.clip(np.asarray(prob), 1e-6, 1 - 1e-6)


def binary_loss(labels, pred):
    p = probabilities(pred)
    return np.where(labels == 1, -np.log(p), -np.log1p(-p))


def prediction_metrics(target, pred):
    return {"log_loss": float(binary_loss(target, pred).mean()),
            "brier": float(np.mean((target - pred) ** 2)),
            "accuracy_at_half": float(np.mean((pred >= .5) == target))}


def train(directory, protocol, population, known):
    shares = recipe_shares([case for case, ids in zip(population, pair_ids(population), strict=True)
                            if set(ids).intersection(known)])
    datasets = [labels(protocol[field], known, shares) for field in ("train_ids", "validation_ids")]
    train_rows, val_rows = [[features(known[code]) for code, _ in part] for part in datasets]
    y, y_val = [np.array([value for _, value in part]) for part in datasets]
    if set(y) != {0, 1} or not len(y_val):
        raise ValueError("insufficient training or validation label diversity")
    tokens = [sorted({r[i] for r in train_rows}) for i in range(CATEGORIES)]
    numeric = np.asarray([r[CATEGORIES:] for r in train_rows])
    scale = np.array([numeric.mean(axis=0), np.maximum(numeric.std(axis=0), 1e-8)])
    matrix = encode(train_rows, tokens, scale)
    validation = encode(val_rows, tokens, scale)
    candidates = {}
    for penalty in CPU_PENALTIES:
        start = perf_counter()
        coef = fit_logit(matrix, y, penalty)
        candidates[f"cpu_logit_{penalty}"] = {
            "kind": "cpu_logit", "coef": coef.tolist(), "seconds": perf_counter() - start,
            **prediction_metrics(y_val, expit(validation @ coef)),
        }
    if protocol["gpu_candidate"]:
        from catboost import CatBoostClassifier

        for depth in GPU_DEPTH:
            model = CatBoostClassifier(iterations=GPU_ITERATIONS, depth=depth, learning_rate=.04,
                                       random_seed=SPLIT_SEED, task_type="GPU", devices="0",
                                       cat_features=list(range(CATEGORIES)), verbose=False,
                                       allow_writing_files=False, thread_count=1)
            start = perf_counter()
            model.fit(train_rows, y)
            seconds = perf_counter() - start
            filename = f"gpu_depth_{depth}.cbm"
            model.save_model(str(directory / filename))
            candidates[f"gpu_catboost_{depth}"] = {
                "kind": "gpu_catboost", "model_file": filename, "seconds": seconds,
                "model_sha256": sha256_file(directory / filename),
                **prediction_metrics(y_val, model.predict_proba(val_rows)[:, 1]),
            }
    winner = min(candidates, key=lambda name: candidates[name]["log_loss"])
    result = {
        "selected": winner, "validation_candidates": candidates, "tokens": tokens, "scale": scale.tolist(),
        "train_count": len(y), "validation_count": len(y_val),
        "fixed_validation": prediction_metrics(y_val, np.full(len(y_val), .5)),
        "marginal_validation": prediction_metrics(y_val, np.full(len(y_val), y.mean())),
        "training_lower_half_rate": float(y.mean()),
        "design_sha256": sha256_file(directory / "design.json"),
        "python": platform.python_version(), "numpy": np.__version__,
    }
    dump(directory / "training.json", result)
    print(f"Selected {winner}. Validation log loss {candidates[winner]['log_loss']:.6f}.", flush=True)


def model_predictions(directory, training, foods):
    model = training["validation_candidates"][training["selected"]]
    rows = [features(food) for food in foods]
    if model["kind"] == "cpu_logit":
        prediction = expit(encode(rows, training["tokens"], np.array(training["scale"]))
                           @ np.array(model["coef"]))
    else:
        from catboost import CatBoostClassifier

        saved = directory / model["model_file"]
        if sha256_file(saved) != model["model_sha256"]:
            raise AssertionError("model file changed after training")
        prediction = CatBoostClassifier().load_model(str(saved)).predict_proba(rows)[:, 1]
    return dict(zip([food.recipe_id for food in foods], probabilities(prediction), strict=True))


def policy_run(initial, scenarios, weights, method):
    start = perf_counter()
    cache = PolicyComputationCache()
    first = None
    if not state_value(initial, cache).certified:
        actions = ordered_actions(initial)
        if method == "B4":
            choose = benchmark.preparation(initial, method, cache)[0]
            initial_choice = choose(initial, None, None)
            first = initial_choice.action_id if initial_choice else None
        elif actions:
            base = share_law(initial, .5)
            atoms = {side: ((pair[0][0], weights[side]), (pair[1][0], 1 - weights[side]))
                     for side, pair in base.items()}
            reference = Reference(initial, actions, atoms)
            scores = [Continuations(reference, action).exact() for action in actions]
            selected = actions[benchmark.first_best(scores)]
            first = selected.action_id

            def choose(state, observed_action, observation):
                if observed_action is None:
                    return selected
                return cached_continuation(reference, initial, state, observed_action, observation, cache)
    if first is None:
        def choose(state, action, value):
            return None
    records = [benchmark.execute(initial, obs, truth, cache, choose) for obs, truth in scenarios]
    return {"records": records, "first": first, "seconds": perf_counter() - start}


def inference(outcomes):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    groups = sorted({r["category"] for r in outcomes})
    indices = [[i for i, r in enumerate(outcomes) if r["category"] == group] for group in groups]
    sample = rng.integers(len(groups), size=(5000, len(groups)))
    world = rng.integers(len(WORLDS), size=(5000, len(WORLDS)))
    sizes = np.array([len(idx) for idx in indices])[sample].sum(axis=1)
    values = {m: np.array([row["policies"][m]["records"] for row in outcomes]) for m in METHODS}
    scores = {m: {"coverage_pct": float(100 * a[:, :, 0].mean()),
                  "mean_queries": float(a[:, :, 1].mean())} for m, a in values.items()}
    comparisons = {}
    for other in ("fixed_prior", "B4"):
        delta = values["learned_prior"] - values[other]
        grouped = np.array([delta[idx].sum(axis=0) for idx in indices])
        resampled = grouped[sample].sum(axis=1)[np.arange(len(sample))[:, None], world]
        paired = resampled.mean(axis=1) / sizes[:, None]
        intervals = np.quantile(paired * [100, 1], [.025, .975], axis=0)
        comparisons[other] = {"coverage_delta_pp": float(100 * delta[:, :, 0].mean()),
                              "coverage_95_ci_pp": intervals[:, 0].tolist(),
                              "queries_delta": float(delta[:, :, 1].mean()),
                              "queries_95_ci": intervals[:, 1].tolist()}
    return scores, comparisons


def evaluate(directory, protocol, test):
    training = read(directory / "training.json")
    if training["design_sha256"] != sha256_file(directory / "design.json"):
        raise AssertionError("training receipt does not match protocol")
    foods = [food for _, _, state in test for food in (state.food_a, state.food_b)]
    known = {f.recipe_id: f for f in foods}
    start = perf_counter()
    pred = model_predictions(directory, training, foods)
    shares = recipe_shares(test)
    actual = labels(sorted(known), known, shares)
    y = np.array([value for _, value in actual])
    predicted = np.array([pred[code] for code, _ in actual])
    prediction = {name: prediction_metrics(y, p) for name, p in (
        ("learned_prior", predicted), ("fixed_prior", np.full(len(y), .5)),
        ("training_marginal", np.full(len(y), training["training_lower_half_rate"])))}
    factors = {key: bounds for _, _, state in test for key, bounds in state.factor_intervals.items()}
    worlds = [generate_factor_world(factors, seed) for seed in WORLDS]
    outcomes = []
    for i, (_, category, state) in enumerate(test):
        a, b = state.food_a.recipe_id, state.food_b.recipe_id
        weights = {FoodSide.A: pred[a], FoodSide.B: pred[b]}
        scenarios = list(benchmark.observations(state, shares[a], shares[b], worlds))
        policies = {m: policy_run(state, scenarios, weights if m == "learned_prior"
                                  else dict.fromkeys(weights, .5), m) for m in METHODS}
        outcomes.append({"pair": [a, b], "category": category, "policies": policies})
        if (i + 1) % 25 == 0:
            print(f"Policy evaluation: {i + 1}/{len(test)} pairs", flush=True)
    scores, comparisons = inference(outcomes)
    with gzip.open(directory / "outcomes.json.gz", mode="xt", encoding="utf-8") as handle:
        json.dump(outcomes, handle)
    result = {
        "design_sha256": training["design_sha256"],
        "training_sha256": sha256_file(directory / "training.json"),
        "test_predictions": [{"recipe": code, "lower_half": label, "p_lower_half": float(pred[code])}
                             for code, label in actual],
        "selected": training["selected"], "prediction": prediction, "test_labeled_recipes": len(y),
        "pairs": len(test), "worlds_per_pair": len(worlds), "categories": len(set(protocol["test_categories"])),
        "first_actions_changed_vs_fixed": sum(r["policies"]["learned_prior"]["first"] !=
                                              r["policies"]["fixed_prior"]["first"] for r in outcomes),
        "coverage_and_queries": scores, "paired_policy_comparisons": comparisons,
        "seconds": perf_counter() - start,
    }
    dump(directory / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "test_predictions"}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "train", "evaluate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    protocol, population, known, test = registry(args.gpu)
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        dump(receipt, protocol)
        print(f"Froze {len(protocol['train_ids'])} training and {len(protocol['validation_ids'])} validation recipes, "
              f"{len(test)} held-out pairs and {len(protocol['reserved_pair_ids'])} additional reserve pairs.",
              flush=True)
    else:
        if json.loads(json.dumps(protocol)) != read(receipt):
            raise ValueError("code, input or design changed after registration")
        if args.mode == "train":
            train(args.output, protocol, population, known)
        else:
            evaluate(args.output, protocol, test)
