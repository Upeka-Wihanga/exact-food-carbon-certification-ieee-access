"""Frozen first-query accuracy and runtime benchmark for selective refinement."""

from argparse import ArgumentParser
import gzip
from itertools import chain
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np

import benchmark_matched_stopping as matched
from adaptivity_bound import CHECK, Continuations
from verify_fcid_enclosures import CellAudit
from food_carbon_cert.disclosure import ShareInterval
from food_carbon_cert.stage26 import ActionKind, Stage26FoodState, Stage26PairState
from food_carbon_cert.uncertainty import FactorInterval

common = matched.common
bench = matched.bench
ROOT = bench.ROOT
TIE = common.TIE
LOSS_FLOOR = 1e-8
STRIPS = (4, 8, 16, 32)
METHODS = ("exact", "strip_screen", "grid9", "grid17", "rectangular64", "refinement")
STRESS_SHIFTS = (0, 1e-12, -1e-12, 1e-8, -1e-8, 1e-4, -1e-4, .02, -.02)


def select_from_scores(scores):
    return bench.first_best(scores) if max(scores) > TIE else None


def refine(reference):
    actions = reference.actions
    options = [Continuations(reference, action) for action in actions]
    exact = {}
    strips_used = {}
    intervals = {}
    padded_actions = set()
    for i, option in enumerate(options):
        value = matched.constant_score(option)
        if value is not None:
            intervals[i] = (value, value)
        elif option.first.kind is ActionKind.SHARE:
            exact[i] = option.exact()
            intervals[i] = (exact[i], exact[i])
        else:
            intervals[i] = (0., 1.)
            padded_actions.add(i)

    def result(selected, route):
        return selected, {"route": route, "integrations": len(exact),
                          "strip_evaluations": sum(strips_used.values()),
                          "intervals": [intervals[i] for i in range(len(actions))]}

    def candidates():
        best_lower = max(lo for lo, _ in intervals.values())
        return [i for i, (_, hi) in intervals.items() if hi >= best_lower - TIE]

    for size in STRIPS:
        for i in candidates():
            if i not in padded_actions:
                continue
            low, high, weights = options[i].enclosure(size)
            lo = max(0., float(weights @ low.max(axis=1)) - CHECK)
            hi = min(1., float(weights @ high.max(axis=1)) + CHECK)
            old_lo, old_hi = intervals[i]
            lo, hi = max(lo, old_lo), min(hi, old_hi)
            if lo > hi:
                # An inconsistent interval invalidates earlier elimination decisions.
                scores = [candidate.exact() for candidate in options]
                exact.update(enumerate(scores))
                intervals.update((j, (score, score)) for j, score in enumerate(scores))
                return result(select_from_scores(scores), "inconsistent_fallback")
            else:
                intervals[i] = (lo, hi)
            strips_used[i] = strips_used.get(i, 0) + size
        if max(hi for _, hi in intervals.values()) <= TIE:
            return result(None, "zero_bound")
        active = candidates()
        if len(active) == 1 and intervals[active[0]][0] > TIE:
            return result(active[0], "separated")

    # Evaluate every candidate that may still be within the canonical tie threshold.
    active = candidates()
    scores = [-float("inf")] * len(actions)
    for i in active:
        if i in padded_actions:
            exact[i] = options[i].exact()
            scores[i] = exact[i]
        else:
            scores[i] = intervals[i][0]
    return result(select_from_scores(scores), "fallback")


def evaluate(method, state, actions, atoms):
    start = perf_counter()
    if method == "rectangular64":
        audit = CellAudit(state, actions, atoms, 64)
        bounds = [audit.score(action) for action in actions]
        selected, record = select_from_scores([sum(x) / 2 for x in bounds]), {"bounds": bounds}
    else:
        reference = common.Reference(state, actions, atoms)
        if method == "refinement":
            selected, record = refine(reference)
        elif method == "strip_screen":
            chosen, record = matched.select(reference, method)
            selected = actions.index(chosen) if chosen is not None else None
        else:
            options = [Continuations(reference, action) for action in actions]
            if method == "exact":
                scores = [option.exact() for option in options]
                record = {"integrations": len(scores)}
            else:
                count = int(method[4:])
                nodes = (np.arange(count) + .5) / count
                scores = [option.grid(nodes) for option in options]
                record = {}
            selected = select_from_scores(scores)
            record["scores"] = scores
    return {"selected": selected, "seconds": perf_counter() - start, **record}


def stress_cases():
    for half_width in (.06, .55):
        for shift in STRESS_SHIFTS:
            key = f"stress-{half_width}-{shift}"
            foods = [Stage26FoodState(side, tuple(keys), 1, ShareInterval(.56, .69))
                     for side, keys in (("A", ("X", "Y")), ("B", ("U", "V")))]
            factors = {k: FactorInterval(c - half_width, c + half_width)
                       for k, c in (("X", 3.), ("Y", 2.), ("U", 3. + shift), ("V", 2.))}
            yield key, None, Stage26PairState(*foods, factors, frozenset(), 2)


def protocol():
    parents = {
        "matched": ROOT / "results/current/coverage-followup/matched/design.json",
        "coverage": ROOT / "results/current/coverage-followup/fcid-confirmation/design.json",
        "screening": matched.PARENT / "design.json",
        "learning": ROOT / "results/current/learned-disclosure/design.json",
    }
    prior = {name: json.loads(file.read_text(encoding="utf-8")) for name, file in parents.items()}
    _, cases = bench.design()
    pairs = bench.pair_ids(cases)
    reserved = set(chain.from_iterable(prior["learning"]["reserved_pair_ids"]))
    if (pairs != prior["screening"]["pair_ids"]
            or len(set(chain.from_iterable(pairs))) != 2 * len(cases)
            or any(not reserved.isdisjoint(pair) for pair in pairs)):
        raise ValueError("screening cohort or reserve exclusion changed")
    paths = [Path(__file__), Path(matched.__file__), Path(common.__file__)]
    paths += sorted((ROOT / "scripts/stage26").glob("*.py"))
    paths += sorted((ROOT / "src/food_carbon_cert").rglob("*.py"))
    sources = prior["coverage"]["input_sha256"]
    if any(common.sha256_file(ROOT / name) != value for name, value in sources.items()):
        raise ValueError("source inputs differ from the archived registration")
    file_hash = common.sha256_file
    design = {"pair_ids": pairs, "groups": [group for _, group, _ in cases],
              "stress_shifts": STRESS_SHIFTS, "stress_half_widths": (.06, .55),
              "methods": METHODS, "strips": STRIPS, "audit_cells": 64, "passes": 3,
              "audit_recipe_stride": 4, "tie_probability": TIE, "loss_floor": LOSS_FLOOR,
              "recipe_speed_target_pct": 10, "input_sha256": sources,
              "previous_design_sha256": {name: file_hash(f) for name, f in parents.items()},
              "code_sha256": {f.resolve().relative_to(ROOT).as_posix(): file_hash(f) for f in paths},
              "protocol_sha256": file_hash(ROOT / "docs/research/selective-refinement-protocol.md")}
    return json.loads(json.dumps(design)), cases


def one_state(index, label, pair, state):
    if common.state_value(state).certified:
        return {"case": pair, "initially_certified": True}
    actions = common.ordered_actions(state)
    if not actions:
        return {"case": pair, "initially_certified": False, "no_actions": True}
    atoms = common.share_law(state, .5)
    results = {}
    for repeat in range(3):
        offset = (index + repeat) % len(METHODS)
        for method in METHODS[offset:] + METHODS[:offset]:
            res = evaluate(method, state, actions, atoms)
            seconds = res.pop("seconds")
            if repeat == 0:
                results[method] = {**res, "seconds": [seconds]}
            else:
                prior = results[method]
                if res != {key: value for key, value in prior.items() if key != "seconds"}:
                    raise AssertionError(("non-deterministic decision", method, pair))
                prior["seconds"].append(seconds)
    exact = results["exact"]
    scores = exact["scores"]
    independent = label == "stress" or index % 4 == 0
    if independent:
        for score, (lo, hi) in zip(scores, results["rectangular64"]["bounds"], strict=True):
            if not lo - CHECK <= score <= hi + CHECK:
                raise AssertionError(("independent enclosure mismatch", pair, lo, score, hi))
    for name, result in results.items():
        choice = result["selected"]
        result["loss_pp"] = 100 * max(0., max(scores) - (scores[choice] if choice is not None else 0.))
        if name == "refinement":
            for score, (lo, hi) in zip(scores, result["intervals"], strict=True):
                if not lo - CHECK <= score <= hi + CHECK:
                    raise AssertionError(("refinement enclosure mismatch", pair, lo, score, hi))
        if independent and choice != exact["selected"]:
            bounds = results["rectangular64"]["bounds"]
            upper = bounds[choice][1] if choice is not None else 0.
            result["independent_positive_gap"] = max(lo for lo, _ in bounds) > upper + CHECK
    return {"case": pair, "actions": [a.action_id for a in actions],
            "independent_audit": independent, "results": results}


def summarize(rows):
    decisions = [row for row in rows if "results" in row]
    summary = {"total_states": len(rows), "decision_states": len(decisions),
               "audited_states": sum(r["independent_audit"] for r in decisions),
               "audited_actions": sum(len(r["actions"]) for r in decisions if r["independent_audit"])}
    if not decisions:
        return summary
    times_exact = np.array([r["results"]["exact"]["seconds"] for r in decisions]).sum(axis=0)
    for name in METHODS:
        records = [r["results"][name] for r in decisions]
        total = np.array([r["seconds"] for r in records]).sum(axis=0)
        changes = sum(r["selected"] != row["results"]["exact"]["selected"]
                      for r, row in zip(records, decisions, strict=True))
        loss = [r["loss_pp"] for r in records]
        summary[name] = {"disagreements": changes,
                         "positive_losses": sum(bool(x > 100 * LOSS_FLOOR) for x in loss),
                         "mean_loss_pp": float(np.mean(loss)), "max_loss_pp": max(loss),
                         "independent_separated_errors": sum(r.get("independent_positive_gap", False)
                                                             for r in records),
                         "seconds_by_pass": total.tolist(),
                         "median_reduction_pct": 100 * float(np.median(1 - total / times_exact))}
    summary["refinement"]["routes"] = {route: sum(r["results"]["refinement"]["route"] == route
                                                 for r in decisions)
                                        for route in ("separated", "zero_bound", "fallback", "inconsistent_fallback")}
    summary["refinement"]["integrations"] = sum(r["results"]["refinement"]["integrations"]
                                               for r in decisions)
    summary["exact"]["integrations"] = sum(len(r["actions"]) for r in decisions)
    return summary


def run(output, design, cases):
    rows = {}
    for label, cohort in (("FCID", cases), ("stress", list(stress_cases()))):
        rows[label] = []
        for i, (key, _, state) in enumerate(cohort):
            pair = [state.food_a.recipe_id, state.food_b.recipe_id] if label == "FCID" else key
            rows[label].append(one_state(i, label, pair, state))
            if (i + 1) % 12 == 0 or i == len(cohort) - 1:
                print(f"{label}: {i + 1}/{len(cohort)} states", flush=True)
    summary = {label: summarize(records) for label, records in rows.items()}
    summary["passes"] = (all(summary[label]["refinement"]["disagreements"] == 0
                             for label in rows)
                         and summary["FCID"]["refinement"]["median_reduction_pct"] >= 10)
    report = {"design_sha256": common.sha256_file(output / "design.json"), "summary": summary,
              "environment": {"python": platform.python_version(), "platform": platform.platform(),
                              "numpy": np.__version__}}
    with gzip.open(output / "states.json.gz", "xt", encoding="utf-8") as f:
        json.dump(rows, f)
    common.dump(output / "summary.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    design, cases = protocol()
    registry = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True, exist_ok=True)
        common.dump(registry, design)
        print(f"Registered {len(cases)} FCID and {len(tuple(stress_cases()))} stress states.", flush=True)
    elif json.loads(registry.read_text(encoding="utf-8")) != design:
        raise ValueError("frozen registration differs from current code or cohort")
    else:
        run(args.output, design, cases)


