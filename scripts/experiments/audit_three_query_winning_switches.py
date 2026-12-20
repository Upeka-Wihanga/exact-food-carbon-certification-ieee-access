"""Audit actual best-action changes on the frozen three-query panel."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/stage26"))
from three_query_cells import _root_brackets, difference, integrate_best, polynomial
from three_query_envelope import ThreeQueryScorer
from verify_three_query_switch import SHARES


PROTOCOL = ROOT / "docs/research/three-query-winning-switch-audit.md"
TIMEOUT = 120


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(record, output, allow_nan=False, indent=2)
        output.write("\n")


def roots_in_cell(polynomials, left, right):
    differences = set()
    for a, b in combinations(set(polynomials), 2):
        coefficients = difference(a, b)
        if coefficients[0] or coefficients[1]:
            leading = next(x for x in coefficients if x)
            differences.add(tuple(x / leading for x in coefficients))

    for bits in (64, 128, 256, 512):
        exact = set()
        irrational = []
        for coefficients in differences:
            for lo, hi in _root_brackets(coefficients, 2**bits):
                if left < hi and lo < right:
                    if lo == hi:
                        exact.add((lo, hi))
                    else:
                        irrational.append((lo, hi))
        barriers = sorted([(left, left), (right, right), *exact, *irrational])
        if barriers[0] == (left, left) and barriers[-1] == (right, right) and all(
            hi < lo for (_, hi), (lo, _) in zip(barriers, barriers[1:])
        ):
            return barriers
    raise ArithmeticError("Candidate roots could not be ordered with 512-bit brackets")


def winning_cells(curves, labels):
    knots = sorted({k for curve in curves for lo, hi, _ in curve for k in (lo, hi)})
    cursors = [0] * len(curves)
    for left, right in zip(knots, knots[1:]):
        polynomials = []
        for i, curve in enumerate(curves):
            while curve[cursors[i]][1] <= left:
                cursors[i] += 1
            lo, hi, values = curve[cursors[i]]
            assert lo <= left < right <= hi
            polynomials.append(values)
        roots = roots_in_cell(polynomials, left, right)
        for bracket, (next_lo, _) in zip(roots, roots[1:]):
            sample = (bracket[1] + next_lo) / 2
            values = [polynomial(poly, sample) for poly in polynomials]
            best = max(values)
            yield bracket, frozenset(label for label, value in zip(labels, values, strict=True) if value == best)


def diagnose(curves, labels):
    cells = iter(winning_cells(curves, labels))
    _, previous = next(cells)
    compatible = previous
    changes = []
    minimum_switches = 0
    cells_count = 1
    for (lo, hi), best in cells:
        cells_count += 1
        if previous != best:
            changes.append({"boundary_bracket": [str(lo), str(hi)], "irrational": lo != hi,
                            "best_left": sorted(previous), "best_right": sorted(best),
                            "disjoint": previous.isdisjoint(best)})
        compatible &= best
        if not compatible:
            minimum_switches += 1
            compatible = best
        previous = best
    return {"comparison_cells": cells_count, "winning_set_changes": len(changes),
            "minimum_switches": minimum_switches,
            "required_switch_boundaries": sum(row["disjoint"] for row in changes),
            "required_irrational_boundaries": sum(row["disjoint"] and row["irrational"] for row in changes),
            "changes": changes}


def curves_for(scorer, first):
    shares = None, None
    _, i = first
    options = scorer.eligible((i,), shares)
    return ([scorer._second_curve(i, shares, action) for action in (None, *options)],
            ("stop", *(scorer.action_id(action) for action in options)))


def worker(state, name):
    scorer = ThreeQueryScorer(state)
    first, = (action for action in scorer.eligible((), (None, None)) if scorer.action_id(action) == name)
    curves, labels = curves_for(scorer, first)
    lo, hi, roots = integrate_best(curves)
    return {"lower": float(lo), "upper": float(hi), "width": float(hi-lo),
            "root_brackets": roots, "pre_envelope_intervals": sum(map(len, curves)),
            **diagnose(curves, labels)}


def control():
    state = {"food_a": {"factor_keys": ["Y", "Z"], "selected_rank": 1,
                        "share_bounds": ["1/2", "7/8"], "share_observed": False},
             "food_b": {"factor_keys": ["X"], "selected_rank": 1,
                        "share_bounds": [1, 1], "share_observed": True},
             "observed_factor_keys": [], "factor_intervals": {"X": [4, 7], "Y": [3, 5], "Z": [4, 14]}}
    scorer = ThreeQueryScorer(state, margin=0, atoms=(tuple((t, Q(1, 2)) for t in SHARES), ()))
    first = "factor", scorer.factor_keys.index("X")
    curves, labels = curves_for(scorer, first)
    lower, _, _ = integrate_best(curves)
    upper_alternative = max(scorer.score(action)[1] for action in scorer.eligible((), (None, None)) if action != first)
    assert lower > upper_alternative
    diagnostic = diagnose(curves, labels)
    assert diagnostic["required_irrational_boundaries"] >= 1
    return {"case": "constructed_wider_optimal_pair", "first_action": "factor:X",
            "best_lower_bound": str(lower), "best_other_upper_bound": str(upper_alternative), **diagnostic}


def run(registration_path, summary_path, ties_path, destination, workers):
    registration, summary, ties = map(read, (registration_path, summary_path, ties_path))
    assert summary["registration_sha256"] == ties["registration_sha256"] == digest(registration_path)
    assert ties["archived_summary_sha256"] == digest(summary_path)
    ties_by_pair = {tuple(row["pair"]): row["exact_maximizers"] for row in ties["cases"]}
    rows = []
    for i, (registered, case) in enumerate(zip(registration["selected"], summary["cases"], strict=True)):
        pair = case["pair"]
        assert registered["pair"] == pair
        winners = ties_by_pair.get(tuple(pair))
        for action in case["actions"]:
            name = action["action"]
            rows.append({"case_index": i, "pair": pair, "action": name,
                         "archived_envelope_status": action["envelope"]["status"],
                         "archived_reference_status": action["reference"]["status"],
                         "in_verified_optimal_set": None if winners is None else name in winners,
                         "archived_envelope": action["envelope"].get("scores")})
    assert len(rows) == summary["registered_actions"]
    destination.mkdir(exist_ok=False, parents=True)
    write(destination / "registration.json", {
        "input_registration_sha256": digest(registration_path), "archived_summary_sha256": digest(summary_path),
        "exact_ties_sha256": digest(ties_path), "protocol_sha256": digest(PROTOCOL),
        "audit_code_sha256": digest(Path(__file__)), "worker_timeout_seconds": TIMEOUT, "cases": rows,
    })

    def check(row):
        if not row["action"].startswith("factor:"):
            return row | {"status": "discrete_first_reply"}
        if row["archived_envelope_status"] != "complete":
            return row | {"status": "archived_" + row["archived_envelope_status"]}
        command = [sys.executable, str(Path(__file__)), str(registration_path),
                   "--worker", str(row["case_index"]), row["action"]]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=TIMEOUT, check=True)
            scores = json.loads(result.stdout)
        except subprocess.TimeoutExpired:
            return row | {"status": "diagnostic_timeout"}
        except subprocess.CalledProcessError as issue:
            return row | {"status": "diagnostic_failure", "reason": issue.stderr.strip().splitlines()[-1:]}
        if any(scores[key] != value for key, value in row["archived_envelope"].items() if key != "compute_seconds"):
            return row | {"status": "archived_score_mismatch", "replayed": scores}
        return row | {"status": "complete", **scores}

    witness = control()
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(check, rows), 1):
            results.append(result)
            print(f"{i}/{len(rows)} {'-'.join(result['pair'])} {result['action']} {result['status']}", flush=True)
    completed = [row for row in results if row["status"] == "complete"]

    def stats(data):
        return {"complete_factor_first_actions": len(data),
                "paths_with_required_switches": sum(row["minimum_switches"] > 0 for row in data),
                "paths_with_required_irrational_boundaries": sum(row["required_irrational_boundaries"] > 0 for row in data),
                "winning_set_changes": sum(row["winning_set_changes"] for row in data),
                "minimum_switches_total": sum(row["minimum_switches"] for row in data),
                "required_irrational_boundaries_total": sum(row["required_irrational_boundaries"] for row in data)}

    report = {"status_counts": dict(Counter(row["status"] for row in results)),
              "all_completed_factor_first_paths": stats(completed),
              "completed_optimal_factor_first_paths": stats([row for row in completed if row["in_verified_optimal_set"]]),
              "constructed_control": witness, "cases": results}
    write(destination / "result.json", report)
    print(json.dumps({key: value for key, value in report.items() if key not in ("cases", "constructed_control")}, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("summary", type=Path, nargs="?")
    parser.add_argument("ties", type=Path, nargs="?")
    parser.add_argument("destination", type=Path, nargs="?")
    parser.add_argument("--worker", nargs=2)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.worker:
        case_index, name = args.worker
        print(json.dumps(worker(read(args.registration)["selected"][int(case_index)]["state"], name)))
    else:
        run(args.registration.resolve(), args.summary, args.ties, args.destination, args.workers)
