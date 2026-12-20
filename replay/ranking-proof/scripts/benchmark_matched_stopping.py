"""Compare exact first-query screening with identical two-query stopping."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import benchmark_exact_stopping as common
from adaptivity_bound import CHECK, STRIPS, bound
from food_carbon_cert.stage26 import ActionKind


bench = common.bench
METHODS = ("exact", "constant_screen", "strip_screen")
PARENT = bench.ROOT / "results/current/screened-policy-benchmark"


def constant_event(event):
    """Classify only events that are structurally full or empty."""
    empty = 0
    for region in event.directions:
        if not len(region.offsets):
            return 1
        if not np.any(region.slopes):
            if np.all(region.offsets < 0):
                return 1
            empty += 1
    return 0 if empty == len(event.directions) else None


def constant_score(continuations):
    """Return a factor-first score when every continuation is constant."""
    if continuations.first.kind is ActionKind.SHARE:
        return None
    scores = []
    for entries in continuations.rows[0]:
        total = 0.
        for event, weight in entries:
            value = constant_event(event)
            if value is None:
                return None
            total += weight * value
        scores.append(total)
    return max(scores)


def select(reference, method):
    actions = reference.actions
    options = [bench.Continuations(reference, action) for action in actions]
    scores = [-float("inf")] * len(actions)
    pending = []
    counts = {"integrated": 0, "constant": 0, "pruned": 0}
    for i, option in enumerate(options):
        score = None if method == "exact" else constant_score(option)
        if score is None:
            upper = bound(option, STRIPS)[1] if (
                method == "strip_screen" and option.first.kind is ActionKind.FACTOR) else 1.
            pending.append((upper, i))
        else:
            scores[i] = score
            counts["constant"] += 1
    best = max(scores)
    for upper, i in sorted(pending, key=lambda item: (-item[0], item[1])):
        # Keep all possible ties in contention. A numerical cushion makes pruning
        # more conservative than the selection tolerance.
        if upper + CHECK < best - common.TIE:
            counts["pruned"] += 1
            continue
        scores[i] = options[i].exact()
        best = max(best, scores[i])
        counts["integrated"] += 1
    return (actions[bench.first_best(scores)] if best > common.TIE else None), counts


def run_policy(initial, scenarios, method):
    start = perf_counter()
    cache = common.PolicyComputationCache()
    first, reference = None, None
    counts = {"integrated": 0, "constant": 0, "pruned": 0}
    if not common.state_value(initial, cache).certified and (actions := common.ordered_actions(initial)):
        reference = common.Reference(initial, actions, common.share_law(initial, .5))
        first, counts = select(reference, method)

    traces = []
    selected = []

    def decide(state, previous, value):
        if previous is None:
            action = first
        else:
            legal = common.ordered_actions(state)
            coordinate = common.normalized_observation(initial, previous, value)
            scores = [common.conditional_value(reference, previous, coordinate, a) for a in legal]
            action = legal[bench.first_best(scores)] if scores and max(scores) > common.TIE else None
        if action is not None:
            selected.append(action.action_id)
        return action

    for obs, truth in scenarios:
        result, spent = bench.execute(initial, obs, truth, cache, decide)
        if spent != len(selected):
            raise AssertionError("query trace does not agree with budget")
        traces.append([result, list(selected)])
        selected.clear()
    return {"first": first.action_id if first else None, "traces": traces, "work": counts,
            "elapsed_seconds": perf_counter() - start}


def protocol():
    design, cases = bench.design()
    frozen = PARENT / "design.json"
    if json.loads(json.dumps(design)) != json.loads(frozen.read_text(encoding="utf-8")):
        raise ValueError("parent experiment or inputs changed")
    receipt = {"source_design_sha256": common.sha256_file(frozen),
               "source_sensitivity_sha256": common.sha256_file(PARENT / "exact_stopping_sensitivity.json"),
               "code_sha256": common.sha256_file(Path(__file__)), "methods": METHODS,
               "scope": "exploratory ablation on the previously evaluated 240 FCID pairs and 32 worlds",
               "stopping": "same no-positive-modeled-value stopping before either query",
               "tests": ["identical first actions, full query traces and certificates", "end-to-end CPU time"],
               "timing": "sequential, fresh per-pair method cache, method order rotated by pair"}
    return receipt, cases


def run(output, cases, receipt):
    shares = common.recipe_shares(cases)
    intervals = {key: value for _, _, state in cases for key, value in state.factor_intervals.items()}
    worlds = [common.generate_factor_world(intervals, seed) for seed in bench.SEEDS]
    parent = json.loads((PARENT / "exact_stopping_sensitivity.json").read_text(encoding="utf-8"))["outcomes"]
    rows = []
    for i, (_, category, state) in enumerate(cases):
        codes = [state.food_a.recipe_id, state.food_b.recipe_id]
        scenarios = list(bench.observations(state, shares[codes[0]], shares[codes[1]], worlds))
        methods = METHODS[i % len(METHODS):] + METHODS[:i % len(METHODS)]
        results = {name: run_policy(state, scenarios, name) for name in methods}
        exact = results["exact"]
        if codes != parent[i]["pair"] or [[r, len(a)] for r, a in exact["traces"]] != parent[i]["exact_stop"]:
            raise AssertionError("exact stop comparator changed")
        for name in METHODS[1:]:
            if any(results[name][field] != exact[field] for field in ("first", "traces")):
                raise AssertionError((name, codes, "end-to-end decisions changed"))
        rows.append({"pair": codes, "category": category, "policies": results})
        if (i + 1) % 60 == 0:
            print(f"Matched stopping: {i + 1}/{len(cases)} pairs", flush=True)
    groups = [[r for r in rows if r["category"] == category] for category in
              sorted({r["category"] for r in rows})]
    rng = np.random.default_rng(bench.BOOTSTRAP_SEED)
    draws = rng.integers(len(groups), size=(5000, len(groups)))
    result = {}
    for name in METHODS:
        per_category = np.array([sum(r["policies"][name]["elapsed_seconds"] for r in g) for g in groups])
        times = per_category[draws].sum(axis=1)
        if name == "exact":
            baseline = times
        work = {k: sum(r["policies"][name]["work"][k] for r in rows)
                for k in ("integrated", "constant", "pruned")}
        result[name] = {"seconds": float(per_category.sum()), "work": work,
                        "runtime_ratio_paired_95_ci": np.quantile(times / baseline, [.025, .975]).tolist()}
    data = [trace for r in rows for trace in r["policies"]["exact"]["traces"]]
    summary = {"results": result, "identical_traces": True, "trials": len(data),
               "certificates": sum(r for r, _ in data), "queries": sum(len(a) for _, a in data),
               "design_sha256": common.sha256_file(output / "design.json"), "design": receipt}
    with gzip.open(output / "outcomes.json.gz", "xt", encoding="utf-8") as stream:
        json.dump(rows, stream)
    common.dump(output / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "design"}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt, cohort = protocol()
    registry = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        common.dump(registry, receipt)
    elif json.loads(registry.read_text(encoding="utf-8")) != json.loads(json.dumps(receipt)):
        raise ValueError("experiment receipt changed")
    else:
        run(args.output, cohort, receipt)
