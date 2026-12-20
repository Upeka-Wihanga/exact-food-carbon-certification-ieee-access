"""Check whether blind outer quadrature explains the recovered score discrepancy."""

from argparse import ArgumentParser
from fractions import Fraction as Q
from functools import cache
from math import inf, nextafter
from pathlib import Path

from scipy.integrate import quad

from audit_three_query_winning_switches import ThreeQueryScorer, curves_for, digest, polynomial, read, write
from summarize_three_query_benchmark import SCORE_TOLERANCE


def blind_control(record, name):
    scorer = ThreeQueryScorer(record, margin=record.get("margin", "1e-12"))
    first, = (action for action in scorer.eligible((), (None, None)) if scorer.action_id(action) == name)
    curves, _ = curves_for(scorer, first)

    @cache
    def evaluate(x):
        exact_x = Q(x)
        return float(max(polynomial(poly, exact_x) for curve in curves for a, b, poly in curve if a <= exact_x <= b))

    results = []
    for count, limit in ((16, 80), (32, 120)):
        pieces = [quad(evaluate, i/count, (i+1)/count, epsabs=2e-9, epsrel=0, limit=limit, full_output=True)
                  for i in range(count)]
        results.append({"pieces": count, "value": sum(part[0] for part in pieces),
                        "warning_count": sum(len(part) > 3 for part in pieces)})
    return results


def midpoint_bounds(case):
    envelope = {row["action"]: row["envelope"]["scores"] for row in case["actions"]}
    grid = envelope[case["midpoint_canonical_choice"]]
    # The archive serializes rational bounds as rounded doubles. Expand by an ULP.
    best_lower = max(Q(nextafter(bound["lower"], -inf)) for bound in envelope.values())
    best_upper = max(Q(nextafter(bound["upper"], inf)) for bound in envelope.values())
    loss_lower = max(Q(0), best_lower-Q(nextafter(grid["upper"], inf)))
    loss_upper = max(Q(0), best_upper-Q(nextafter(grid["lower"], -inf)))
    return {"pair": case["pair"], "midpoint_choice": case["midpoint_canonical_choice"],
            "reference_choice": case["eligible_choices"]["reference"],
            "loss_pp_bounds": [float(100*loss_lower), float(100*loss_upper)],
            "strictly_positive": loss_lower > 0}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for label in ("registration", "followup", "gap_diagnostic", "output"):
        parser.add_argument(label, type=Path)
    args = parser.parse_args()
    registration, followup, diagnosis = map(read, (args.registration, args.followup, args.gap_diagnostic))
    cases = []
    guided = {(tuple(row["pair"]), row["first_action"]): row for row in diagnosis["cases"]}
    for original, checked in zip(registration["selected"], followup["cases"], strict=True):
        assert original["pair"] == checked["pair"]
        for row in checked["actions"]:
            if row.get("paired_absolute_error", 0) <= SCORE_TOLERANCE:
                continue
            blind = blind_control(original["state"], row["action"])
            archived = row["reference"]["scores"]
            deviations = [abs(value["value"]-archived[key]) for value, key in zip(blind, ("coarse", "fine"), strict=True)]
            diagnosis_row = guided[tuple(checked["pair"]), row["action"]]
            cases.append({"pair": checked["pair"], "first_action": row["action"],
                          "original_gap": row["paired_absolute_error"],
                          "blind_quadrature_on_exact_continuation_values": blind,
                          "blind_vs_original_nested_integration_gaps": deviations,
                          "partition_guided_nested_gap": diagnosis_row["partition_guided_difference"],
                          "registered_comparison_status": "above_tolerance"})
    result = {"followup_sha256": digest(args.followup), "gap_diagnostic_sha256": digest(args.gap_diagnostic),
              "source_sha256": digest(Path(__file__)), "cases": cases,
              "resolved_midpoint_losses": [midpoint_bounds(case) for case in followup["cases"]
                                           if case.get("midpoint_loss_resolved")]}
    write(args.output, result)
    print(result)
