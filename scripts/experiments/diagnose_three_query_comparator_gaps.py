"""Diagnose completed but disagreeing three-query comparator scores."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from math import sqrt
from pathlib import Path

from audit_three_query_winning_switches import (
    ThreeQueryScorer, curves_for, digest, polynomial, read, roots_in_cell, write,
)
from crosscheck_three_query_winning_switches import conditional_scores, state_from_record
from summarize_three_query_benchmark import SCORE_TOLERANCE


def diagnose(state, action_name):
    margin = state.get("margin", "1e-12")
    scorer = ThreeQueryScorer(state, margin=margin)
    first, = (action for action in scorer.eligible((), (None, None)) if scorer.action_id(action) == action_name)
    curves, labels = curves_for(scorer, first)
    knots = sorted({x for curve in curves for lo, hi, _ in curve for x in (lo, hi)})
    numerical = conditional_scores(state_from_record(state), action_name, float(margin))
    rational_area = numerical_area = 0.
    count = 0
    worst = {"absolute_difference": 0.}
    omitted_mass = Q(0)
    for lo, hi in zip(knots, knots[1:]):
        polys = [next(poly for a, b, poly in curve if a <= lo < hi <= b) for curve in curves]
        roots = roots_in_cell(polys, lo, hi)
        omitted_mass += sum(b-a for a, b in roots)
        for (_, a), (b, _) in zip(roots, roots[1:]):
            center, half = float((a+b)/2), float((b-a)/2)
            for offset in (-half/sqrt(3), half/sqrt(3)):
                x = center + offset
                exact = {label: float(polynomial(poly, Q(x))) for label, poly in zip(labels, polys, strict=True)}
                observed = numerical(x)
                assert set(observed) == set(exact)
                rational_area += half*max(exact.values())
                numerical_area += half*max(observed.values())
                for label in labels:
                    error = abs(exact[label]-observed[label])
                    if error > worst["absolute_difference"]:
                        worst = {"absolute_difference": error, "normalized_first_reply": x,
                                 "second_action": label, "exact": exact[label], "numerical": observed[label]}
                count += 1
    return {"quadrature_probes": count, "omitted_root_bracket_mass": str(omitted_mass),
            "rational_envelope_at_common_nodes": rational_area,
            "nested_numerical_at_common_nodes": numerical_area, "worst_conditional_probe": worst}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("frozen_registration", type=Path)
    parser.add_argument("followup_summary", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    registration, followup = map(read, (args.frozen_registration, args.followup_summary))
    assert followup["registration_sha256"] == digest(args.frozen_registration)
    candidates = []
    for registered, case in zip(registration["selected"], followup["cases"], strict=True):
        assert registered["pair"] == case["pair"]
        for row in case["actions"]:
            if row.get("paired_absolute_error", 0) > SCORE_TOLERANCE:
                candidates.append((registered, row))
    plan = args.destination.with_name("gap-diagnostic-registration.json")
    write(plan, {"scope": "Check every completed score pair outside the original tolerance. Use the nested "
                          "reference at two Gauss nodes per exact outer envelope cell. This diagnostic shares "
                          "the outer partition with the envelope, and the frozen comparison uses no such knots.",
                 "source_sha256": digest(Path(__file__)), "frozen_registration_sha256": digest(args.frozen_registration),
                 "followup_summary_sha256": digest(args.followup_summary), "tolerance": SCORE_TOLERANCE,
                 "cases": [{"pair": reg["pair"], "first_action": row["action"]} for reg, row in candidates]})
    outcomes = []
    for registered, row in candidates:
        result = {"pair": registered["pair"], "first_action": row["action"],
                  "registered_difference": row["paired_absolute_error"],
                  **diagnose(registered["state"], row["action"])}
        estimate = result["nested_numerical_at_common_nodes"]
        bounds = row["envelope"]["scores"]
        error = max(0., bounds["lower"]-estimate, estimate-bounds["upper"])
        result.update(exact_score_enclosure=[bounds["lower"], bounds["upper"]],
                      partition_guided_difference=error, within_original_tolerance=error <= SCORE_TOLERANCE)
        outcomes.append(result)
        print(result, flush=True)
    write(args.destination, {"registration_sha256": digest(plan), "cases": outcomes})
