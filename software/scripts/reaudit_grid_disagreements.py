"""Independently re-audit saved FCID scoring disagreements and cluster by category."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

import benchmark_selective_refinement as benchmark
from verify_fcid_enclosures import CellAudit
from verify_selective_refinement import read_states

ROOT = benchmark.ROOT
ORIGINAL = ROOT / "results/current/selective-refinement"
METHODS = ("grid9", "grid17", "rectangular64")
CELLS = (64, 128, 256)
LOSS = 1e-8
CHECK = 2e-9
SEED = 20261128
REPLICATES = 10_000


def inputs():
    original_design = json.loads((ORIGINAL / "design.json").read_bytes())
    design, cases = benchmark.protocol()
    if design != original_design:
        raise ValueError("Original benchmark registration no longer matches")
    rows = read_states(ORIGINAL)["FCID"]
    if [row["case"] for row in rows] != design["pair_ids"]:
        raise ValueError("Saved FCID rows differ from registered pair order")
    sources = (Path(__file__), ORIGINAL / "design.json", ORIGINAL / "states.json.gz",
               ROOT / "docs/research/grid-disagreement-reaudit-protocol.md")
    registration = {
        "sources": {p.resolve().relative_to(ROOT).as_posix(): benchmark.common.sha256_file(p)
                    for p in sources},
        "methods": list(METHODS), "cells_per_axis": list(CELLS), "loss_probability": LOSS,
        "enclosure_check_probability": CHECK, "bootstrap_seed": SEED,
        "bootstrap_replicates": REPLICATES,
        "cases": [{"pair": row["case"], "methods": [
            name for name in METHODS if row["results"][name]["selected"] !=
            row["results"]["exact"]["selected"]]} for row in rows if "results" in row],
    }
    return registration, rows, cases


def score_bounds(checker, index, actions, scores, intervals):
    if index is None:
        return 0., 0.
    lo, hi = checker.score(actions[index])
    prior_lo, prior_hi = intervals.get(index, (0., 1.))
    interval = max(lo, prior_lo), min(hi, prior_hi)
    if interval[0] > interval[1] or not interval[0] - CHECK <= scores[index] <= interval[1] + CHECK:
        raise ValueError(("incompatible enclosure", index, interval, scores[index]))
    intervals[index] = interval
    return interval


def audit_case(row, state, methods):
    results = row["results"]
    actions = benchmark.common.ordered_actions(state)
    if [action.action_id for action in actions] != row["actions"]:
        raise ValueError("Saved actions differ from reconstructed choices")
    scores = results["exact"]["scores"]
    best = int(np.argmax(scores))
    atoms = benchmark.common.share_law(state, .5)
    records, intervals = {}, {}
    history = {name: [] for name in methods}
    for cells in CELLS:
        checker = CellAudit(state, actions, atoms, cells)
        for name in methods:
            if name in records:
                continue
            alternative = results[name]["selected"]
            witness = best if best != alternative else results["exact"]["selected"]
            try:
                w = score_bounds(checker, witness, actions, scores, intervals)
                a = score_bounds(checker, alternative, actions, scores, intervals)
            except ValueError as exc:
                records[name] = {"classification": "check_failed", "detail": str(exc),
                                 "cells_per_axis": cells}
                continue
            lower, upper = w[0] - a[1], w[1] - a[0]
            history[name].append({"cells_per_axis": cells, "gap_pp": [100 * lower, 100 * upper]})
            classification = ("confirmed" if lower > LOSS else
                              "contradicted" if upper < -LOSS else "unresolved")
            if classification != "unresolved" or cells == CELLS[-1]:
                records[name] = {
                    "classification": classification, "history": history[name],
                    "direct_loss_pp": results[name]["loss_pp"],
                    "alternative": actions[alternative].action_id if alternative is not None else None,
                    "witness": actions[witness].action_id if witness is not None else None,
                }
        if len(records) == len(methods):
            break
    return records


def bootstrap(rows, cases):
    groups = {}
    for row, (_, category, _) in zip(rows, cases, strict=True):
        if "results" not in row:
            continue
        losses = np.array([row["results"][name]["loss_pp"] for name in METHODS])
        groups.setdefault(category, []).append(np.array([100 * (losses > 100 * LOSS), losses]))
    names = sorted(groups)
    sizes = np.array([len(groups[name]) for name in names])
    sums = np.array([np.sum(groups[name], axis=0) for name in names])
    draws = np.random.default_rng(SEED).integers(len(names), size=(REPLICATES, len(names)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)[:, None, None]
    points = sums.sum(axis=0) / sizes.sum()

    def summary(points, sample):
        return {measure: {"estimate": float(points[i]),
                          "interval95": np.quantile(sample[:, i], [.025, .975]).tolist()}
                for i, measure in enumerate(("loss_frequency_pct", "mean_loss_pp"))}

    return {"categories": len(names), "states": int(sizes.sum()),
            "methods": {name: summary(points[:, i], means[:, :, i])
                        for i, name in enumerate(METHODS)},
            "contrasts": {f"grid9_minus_{name}": summary(points[:, 0] - points[:, i],
                                                        means[:, :, 0] - means[:, :, i])
                          for i, name in enumerate(METHODS) if i}}


def run(output, registration, rows, cases):
    start = perf_counter()
    records = []
    plans = {tuple(entry["pair"]): entry["methods"] for entry in registration["cases"]}
    for row, (_, _, state) in zip(rows, cases, strict=True):
        methods = plans.get(tuple(row["case"]), [])
        if methods:
            records.append({"pair": row["case"], "methods": audit_case(row, state, methods)})
            if len(records) % 10 == 0:
                print(f"Audited {len(records)} distinct recipe states", flush=True)
    counts = {}
    for name in METHODS:
        classifications = [r["methods"][name]["classification"] for r in records
                           if name in r["methods"]]
        counts[name] = {key: classifications.count(key)
                        for key in ("confirmed", "unresolved", "contradicted", "check_failed")}
    report = {"summary": counts, "cluster_bootstrap": bootstrap(rows, cases),
              "runtime_seconds": perf_counter() - start, "records": records}
    benchmark.common.dump(output / "result.json", report)
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
    if any(arm["check_failed"] for arm in counts.values()):
        raise SystemExit("Independent check failure recorded in result.json")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    registration, rows, cases = inputs()
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True, exist_ok=True)
        benchmark.common.dump(receipt, registration)
        print("Disagreement counts:", {name: sum(name in r["methods"] for r in registration["cases"])
                                       for name in METHODS})
    else:
        if json.loads(receipt.read_bytes()) != registration:
            raise ValueError("Re-audit registration changed")
        run(args.output, registration, rows, cases)
