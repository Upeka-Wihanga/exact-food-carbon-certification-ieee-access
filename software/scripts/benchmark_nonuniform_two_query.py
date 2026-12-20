"""Compare exact envelope integration and adaptive quadrature under matched laws."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from scipy.integrate import quad

import benchmark_selective_refinement as benchmark
from adaptivity_bound import Continuations
from food_carbon_cert.stage26 import ActionKind
from two_query_reference import Region, integrate_max


LAWS = {
    "uniform": ((0., 1., 1.),),
    "lower_weighted": ((0., .5, 1.5), (.5, 1., .5)),
    "upper_weighted": ((0., .5, .5), (.5, 1., 1.5)),
}
TOLERANCE = 1e-9


def slab(region, left, right):
    """Map a second-factor scoring band to a unit interval."""
    slopes = region.slopes.copy()
    offsets = region.offsets + left * slopes[:, -1]
    slopes[:, -1] *= right - left
    return Region.build(slopes, offsets)


class WeightedContinuations(Continuations):
    def __init__(self, reference, first, bands):
        self.bands = bands
        self.partitions = {}
        super().__init__(reference, first)

    def weighted_parts(self, event):
        key = id(event)
        if key not in self.partitions:
            self.partitions[key] = [
                (slab(region, left, right), density * (right - left))
                for region in event.directions for left, right, density in self.bands if density
            ]
        return self.partitions[key]

    def probabilities(self, row, prefix):
        values = []
        for entries in row:
            total = 0.
            for event, weight in entries:
                dimensions = event.directions[0].slopes.shape[1]
                if dimensions == len(prefix):
                    total += weight * event.includes(prefix)
                else:
                    for region, band_mass in self.weighted_parts(event):
                        lo, hi = region.slice(prefix)
                        total += weight * band_mass * (hi - lo)
            values.append(total)
        return values

    def factor_integrand(self):
        row = self.rows[0]
        cuts = {left for left, _, _ in self.bands[1:]}
        for entries in row:
            for event, _ in entries:
                if event.directions[0].slopes.shape[1] == 1:
                    cuts.update(event.breakpoints())
                else:
                    for region, _ in self.weighted_parts(event):
                        cuts.update(region.polygon[:, 0])
        knots = sorted(x for x in cuts if 0 < x < 1)

        def values(x):
            density = next(d for lo, hi, d in self.bands if lo <= x < hi or x == hi == 1)
            return [density * p for p in self.probabilities(row, (x,))]

        return values, knots

    def score(self, method):
        if self.first.kind is ActionKind.SHARE:
            return super().exact(), 0, 0.
        values, knots = self.factor_integrand()
        if method == "envelope":
            return integrate_max(values, knots)[0], 0, 0.
        # The comparator gets the same affine pieces, but does not enumerate
        # crossings of the continuation envelope.
        edges = np.asarray([0., *knots, 1.])
        widths = np.diff(edges)
        first = np.asarray([values(x + w / 3) for x, w in zip(edges, widths)])
        second = np.asarray([values(x + 2 * w / 3) for x, w in zip(edges, widths)])
        slopes = 3 * (second - first)
        intercepts = 2 * first - second

        total = estimated_error = 0.
        calls = 0
        # Integrate in local coordinates so adjacent almost-equal geometry
        # knots do not create subintervals near machine spacing for QUADPACK.
        for width, intercept, slope in zip(widths, intercepts, slopes, strict=True):
            value, error, details, *warning = quad(
                lambda position: max(intercept + position * slope), 0, 1,
                full_output=1, epsabs=TOLERANCE, epsrel=TOLERANCE, limit=128)
            if warning:
                raise ArithmeticError(warning[0])
            total += width * value
            estimated_error += width * error
            calls += details["neval"]
        return total, calls, estimated_error


def score_case(index, state, saved):
    actions = benchmark.common.ordered_actions(state)
    if benchmark.common.state_value(state).certified or not actions:
        return None
    atoms = benchmark.common.share_law(state, .5)
    arms = {}
    for law, bands in LAWS.items():
        arms[law] = {}
        for repeat in range(3):
            methods = ("envelope", "quadrature")
            if (index + repeat) % 2:
                methods = methods[::-1]
            for method in methods:
                started = perf_counter()
                reference = benchmark.common.Reference(state, actions, atoms)
                records = [WeightedContinuations(reference, action, bands).score(method)
                           for action in actions]
                elapsed = perf_counter() - started
                # Convert the numerical outputs before putting them in the replay receipt.
                scores, evaluations, errors = map(list, zip(*records, strict=True))
                current = {"scores": list(map(float, scores)), "calls": sum(evaluations),
                           "estimated_error": max(errors),
                           "selected": benchmark.select_from_scores(scores)}
                if repeat == 0:
                    arms[law][method] = current | {"seconds": [elapsed]}
                else:
                    prior = arms[law][method]
                    assert current == {k: v for k, v in prior.items() if k != "seconds"}
                    prior["seconds"].append(elapsed)
        scored = arms[law]
        ref = scored["envelope"]
        selected = scored["quadrature"]["selected"]
        scored["loss_pp"] = 100 * (max(ref["scores"]) -
                                   (ref["scores"][selected] if selected is not None else 0.))
        if law == "uniform" and saved is not None:
            np.testing.assert_allclose(ref["scores"], saved["results"]["exact"]["scores"],
                                       atol=2e-9, rtol=0)
    return {"actions": [a.action_id for a in actions], "laws": arms}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    original, recipes = benchmark.protocol()
    folder = benchmark.ROOT / "results/current/selective-refinement"
    from verify_selective_refinement import read_states
    saved = read_states(folder)["FCID"]
    design = {
        "laws": LAWS, "quadrature_tolerance": TOLERANCE, "passes": 3,
        "comparator": "QUADPACK on the same affine pieces in local coordinates, without envelope crossings",
        "stage26_protocol": original,
        "source_hashes": {p.resolve().relative_to(benchmark.ROOT).as_posix():
                          benchmark.common.sha256_file(p)
                          for p in (Path(__file__), folder / "design.json", folder / "states.json.gz")},
        "scope": "Historical 240 FCID benchmark cases and 18 constructed stress cases",
    }
    design = json.loads(json.dumps(design))
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        benchmark.common.dump(receipt, design)
        return
    if json.loads(receipt.read_bytes()) != design:
        raise ValueError("Benchmark registration changed")
    cohorts = {"FCID": recipes, "stress": list(benchmark.stress_cases())}
    results = defaultdict(list)
    summary = {}
    for name, cases in cohorts.items():
        for i, (label, _, state) in enumerate(cases):
            result = score_case(i, state, saved[i] if name == "FCID" else None)
            if result is not None:
                results[name].append(result | {"case": label})
            if (i + 1) % 12 == 0:
                print(f"{name}: {i + 1}/{len(cases)}", flush=True)
        rows = results[name]
        summary[name] = {}
        uniform_choices = [r["laws"]["uniform"]["envelope"]["selected"] for r in rows]
        for law in LAWS:
            arms = [r["laws"][law] for r in rows]
            summary[name][law] = {
                "decision_states": len(arms),
                "nonuniform_action_changes": sum(r["envelope"]["selected"] != choice
                                                 for r, choice in zip(arms, uniform_choices, strict=True)),
                "quadrature_action_disagreements": sum(r["envelope"]["selected"] != r["quadrature"]["selected"]
                                                        for r in arms),
                "quadrature_loss_pp_max": max(r["loss_pp"] for r in arms),
                "quadrature_score_error_pp_max": max(
                    100 * float(np.max(np.abs(np.subtract(r["envelope"]["scores"],
                                                         r["quadrature"]["scores"])))) for r in arms),
                "median_seconds": {method: float(np.median(
                    np.sum([r[method]["seconds"] for r in arms], axis=0)))
                                   for method in ("envelope", "quadrature")},
            }
    benchmark.common.dump(args.output / "result.json", {"summary": summary, "records": results,
                                                        "python": platform.python_version()})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
