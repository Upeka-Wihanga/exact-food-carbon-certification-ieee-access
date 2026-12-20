"""Cross-check diagnosed optimal paths with the nested two-query reference."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec

from audit_three_query_winning_switches import curves_for, digest, read, write
from run_three_query_benchmark import (
    Continuations, Reference, apply_observation, ordered_actions, share_law, state_from_record,
)
from three_query_cells import integrate_best, integrate_polynomial
from three_query_envelope import ThreeQueryScorer


TOLERANCE = 2e-7


def conditional_scores(state, action_name, margin):
    first, = (a for a in ordered_actions(state) if a.action_id == action_name)
    box = state.factor_intervals[action_name.removeprefix("factor:")]

    def evaluate(x):
        updated = apply_observation(state, first.acquisition, box.lower + x*(box.upper-box.lower))
        available = ordered_actions(updated)
        reference = Reference(updated, available, share_law(updated, 0.5), margin=margin)
        stop = reference.event(()).includes(())
        if stop:
            return {"stop": 1., **{action.action_id: 1. for action in available}}
        return {"stop": 0., **{action.action_id: Continuations(reference, action).exact() for action in available}}

    return evaluate


def crosscheck(record, row):
    margin = record.get("margin", "1e-12")
    scorer = ThreeQueryScorer(record, margin=margin)
    first, = (a for a in scorer.eligible((), (None, None)) if scorer.action_id(a) == row["action"])
    curves, labels = curves_for(scorer, first)
    exact_fixed = {label: sum(integrate_polynomial(poly, lo, hi) for lo, hi, poly in curve)
                   for label, curve in zip(labels, curves, strict=True)}
    lo, hi, _ = integrate_best(curves)
    assert (float(lo), float(hi)) == (row["lower"], row["upper"])
    fixed_best = max(exact_fixed.values())
    gain = (lo-fixed_best, hi-fixed_best)
    assert gain[0] > 0

    calculate = conditional_scores(state_from_record(record), row["action"], float(margin))
    points = [(Q(0), Q(0)), *(tuple(map(Q, item["boundary_bracket"])) for item in row["changes"]), (Q(1), Q(1))]
    expected_sets = [row["changes"][0]["best_left"], *(item["best_right"] for item in row["changes"])]
    samples = []
    for (_, left), (right, _), expected in zip(points[:-1], points[1:], expected_sets, strict=True):
        x = (left+right)/2
        scores = calculate(float(x))
        assert set(scores) == set(labels)
        best = max(scores.values())
        numerical = sorted(label for label, value in scores.items() if best-value <= TOLERANCE)
        status = ("agreement" if numerical == expected else "unresolved_numerical_tie"
                  if set(expected) < set(numerical) else "disagreement")
        samples.append({"normalized_x": str(x), "exact_maximizers": expected, "numerical_maximizers": numerical,
                        "numerical_scores": scores, "status": status})

    def integrand(x):
        scores = calculate(x)
        return np.array([*(scores[a] for a in labels), max(scores.values())])

    integrals, estimated_error, info = quad_vec(
        integrand, 0., 1., points=np.linspace(0, 1, 17)[1:-1], epsabs=1e-10, epsrel=1e-10,
        limit=3000, full_output=True,
    )
    fixed_numeric = dict(zip(labels, map(float, integrals[:-1]), strict=True))
    fixed_error = max(abs(fixed_numeric[a]-float(exact_fixed[a])) for a in labels)
    adaptive_error = abs(float(integrals[-1])-float((lo+hi)/2))
    return {"pair": row["pair"], "first_action": row["action"],
            "status": "agree" if info.success and max(fixed_error, adaptive_error) <= TOLERANCE else "inconclusive",
            "samples": samples, "fixed_seconds_exact": {a: str(score) for a, score in exact_fixed.items()},
            "fixed_seconds_numerical": fixed_numeric, "adaptive_numerical": float(integrals[-1]),
            "adaptive_exact_enclosure": [str(lo), str(hi)],
            "gain_over_best_fixed_second_enclosure": [str(a) for a in gain],
            "gain_over_best_fixed_second_pp_enclosure": [float(100*a) for a in gain],
            "numerical_max_fixed_error": fixed_error, "numerical_adaptive_error": adaptive_error,
            "numerical_reported_error": float(estimated_error), "quadrature_success": bool(info.success),
            "quadrature_message": info.message, "quadrature_evaluations": info.neval}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("frozen_registration", type=Path)
    parser.add_argument("switch_audit", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    reg, audit = map(read, (args.frozen_registration, args.switch_audit))
    candidates = [row for row in audit["cases"] if row["status"] == "complete"
                  and row["in_verified_optimal_set"] and row["minimum_switches"]]
    write(args.destination.with_name("crosscheck-registration.json"), {
        "protocol": "Check every reexecuted optimal first factor path that requires switching. Sample midpoints "
                    "between diagnosed winner-set changes. Integrate all fixed-second and adaptive values with "
                    "nested numerical quadrature seeded only with evenly spaced factor intervals.",
        "three_query_registration_sha256": digest(args.frozen_registration),
        "switch_audit_sha256": digest(args.switch_audit), "crosscheck_source_sha256": digest(Path(__file__)),
        "tolerance": TOLERANCE, "case_actions": [{"pair": row["pair"], "action": row["action"]} for row in candidates],
    })
    results = []
    for row in candidates:
        state = reg["selected"][row["case_index"]]
        assert state["pair"] == row["pair"]
        result = crosscheck(state["state"], row)
        results.append(result)
        print(row["pair"], row["action"], result["status"],
              result["gain_over_best_fixed_second_pp_enclosure"],
              [sample["status"] for sample in result["samples"]], flush=True)
    write(args.destination, {"registration_sha256": digest(args.destination.with_name("crosscheck-registration.json")),
                             "paths": results})
