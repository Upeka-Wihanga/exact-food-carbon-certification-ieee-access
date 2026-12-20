"""Evaluate a sorted upper hull for exact two-query continuation integration."""

from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import quad

from benchmark_nonuniform_two_query import LAWS, TOLERANCE, WeightedContinuations, benchmark
from food_carbon_cert.stage26 import ActionKind
from two_query_reference import integrate_max


def hull_integral(intercepts, slopes):
    """Integrate the upper envelope of affine lines on [0, 1]."""
    hull = []
    starts = []
    for slope, intercept in sorted(zip(slopes, intercepts, strict=True)):
        if hull and hull[-1][0] == slope:
            if hull[-1][1] >= intercept:
                continue
            hull.pop()
            starts.pop()
        while hull:
            old_slope, old_intercept = hull[-1]
            crossing = (old_intercept - intercept) / (slope - old_slope)
            if crossing > starts[-1]:
                break
            hull.pop()
            starts.pop()
        hull.append((slope, intercept))
        starts.append(crossing if len(hull) > 1 else -float("inf"))

    total = 0.
    for (slope, intercept), start, end in zip(hull, starts, [*starts[1:], float("inf")],
                                             strict=True):
        left, right = max(0., start), min(1., end)
        if right > left:
            total += (right - left) * (intercept + slope * ((left + right) / 2))
    return float(total)


def factor_score(option, method):
    values, knots = option.factor_integrand()
    if method == "pairwise":
        return integrate_max(values, knots)[0]
    total = 0.
    cuts = [0., *knots, 1.]
    for left, right in zip(cuts, cuts[1:]):
        width = right - left
        early = np.asarray(values(left + width / 3))
        late = np.asarray(values(left + 2 * width / 3))
        slopes = 3 * (late - early)
        intercepts = 2 * early - late
        if method == "hull":
            mass = hull_integral(intercepts, slopes)
        else:
            mass, _, _, *warning = quad(
                lambda t: max(intercepts + t * slopes), 0., 1.,
                full_output=1, epsabs=TOLERANCE, epsrel=TOLERANCE, limit=128)
            if warning:
                raise ArithmeticError(warning[0])
        total += width * mass
    return float(total)


METHODS = ("pairwise", "quadrature", "hull")
ORDERS = tuple(permutations(METHODS))
ERROR_LIMIT = 2e-9


def check_case(index, state):
    actions = benchmark.common.ordered_actions(state)
    if benchmark.common.state_value(state).certified or not actions:
        return None
    atoms = benchmark.common.share_law(state, .5)
    results = {}
    for law, bands in LAWS.items():
        results[law] = {}
        for repeat in range(3):
            for method in ORDERS[(index + repeat) % len(ORDERS)]:
                started = perf_counter()
                reference = benchmark.common.Reference(state, actions, atoms)
                scores = []
                for action in actions:
                    option = WeightedContinuations(reference, action, bands)
                    score = (option.exact() if action.kind is ActionKind.SHARE else
                             factor_score(option, method))
                    scores.append(float(score))
                elapsed = perf_counter() - started
                selected = benchmark.select_from_scores(scores)
                if repeat == 0:
                    results[law][method] = {"scores": scores, "selected": selected, "seconds": []}
                record = results[law][method]
                assert record["scores"] == scores and record["selected"] == selected
                record["seconds"].append(elapsed)
        np.testing.assert_allclose(results[law]["hull"]["scores"],
                                   results[law]["pairwise"]["scores"], atol=ERROR_LIMIT, rtol=0)
    return results


def scaling():
    """Time the integration kernels separately as continuation count changes."""
    rng = np.random.default_rng(20261129)
    output = []
    for count in (4, 16, 64, 256):
        # Tangents generate a dense active envelope with no repeated slopes.
        centers = np.linspace(0., 1., count)
        slopes, intercepts = centers, -centers ** 2 / 2
        order = rng.permutation(count)
        slopes, intercepts = slopes[order], intercepts[order]
        row = {"lines": count}
        for method in ("pairwise", "hull"):
            times = []
            for _ in range(7):
                start = perf_counter()
                value = (hull_integral(intercepts, slopes) if method == "hull" else
                         integrate_max(lambda x: intercepts + x * slopes, ())[0])
                times.append(perf_counter() - start)
            row[method] = {"value": value, "median_seconds": float(np.median(times))}
        if abs(row["hull"]["value"] - row["pairwise"]["value"]) > ERROR_LIMIT:
            raise AssertionError("controlled hull case disagrees with pairwise")
        output.append(row)
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original, recipes = benchmark.protocol()
    folder = benchmark.ROOT / "results/current/nonuniform-two-query-local"
    previous = json.loads((folder / "result.json").read_bytes())
    sources = (Path(__file__), Path(__file__).with_name("benchmark_nonuniform_two_query.py"),
               folder / "design.json", folder / "result.json")
    design = {
        "source_hashes": {p.resolve().relative_to(benchmark.ROOT).as_posix():
                          benchmark.common.sha256_file(p) for p in sources},
        "scope": "Same FCID and stress cases, factor laws, observations and actions as parent benchmark",
        "parent_protocol": original, "methods": list(METHODS), "repeats": 3,
        "score_agreement_absolute_tolerance": ERROR_LIMIT,
        "synthetic_line_counts": [4, 16, 64, 256],
    }
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        benchmark.common.dump(receipt, design)
        return
    if json.loads(receipt.read_bytes()) != design:
        raise ValueError("Hull benchmark registration changed")
    cohorts = {"FCID": recipes, "stress": list(benchmark.stress_cases())}
    records = {}
    summary = {}
    for cohort, cases in cohorts.items():
        # Use the frozen order even when a stress case has no recipe-pair ID.
        expected = iter(previous["records"][cohort])
        records[cohort] = []
        for i, (label, _, state) in enumerate(cases):
            scores = check_case(i, state)
            if scores is not None:
                anchor = next(expected)
                assert anchor["case"] == label
                for law, values in scores.items():
                    np.testing.assert_allclose(values["pairwise"]["scores"],
                                               anchor["laws"][law]["envelope"]["scores"],
                                               atol=ERROR_LIMIT, rtol=0)
                records[cohort].append({"case": label, "laws": scores})
            if (i + 1) % 24 == 0:
                print(f"{cohort}: {i + 1}/{len(cases)}", flush=True)
        assert next(expected, None) is None
        summary[cohort] = {}
        for law in LAWS:
            rows = [r["laws"][law] for r in records[cohort]]
            summary[cohort][law] = {
                "states": len(rows),
                "median_seconds": {method: float(np.median(
                    np.sum([r[method]["seconds"] for r in rows], axis=0))) for method in METHODS},
                "hull_disagreements": sum(r["hull"]["selected"] != r["pairwise"]["selected"] for r in rows),
                "hull_max_score_difference_pp": 100 * max(
                    float(np.max(np.abs(np.subtract(r["hull"]["scores"], r["pairwise"]["scores"]))))
                    for r in rows),
                "quadrature_disagreements": sum(r["quadrature"]["selected"] != r["pairwise"]["selected"]
                                               for r in rows),
            }
    output = {"summary": summary, "scaling": scaling(), "records": records}
    benchmark.common.dump(args.output / "result.json", output)
    print(json.dumps({k: v for k, v in output.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
