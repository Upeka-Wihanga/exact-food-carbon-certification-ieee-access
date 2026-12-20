"""Compare certified affine screens with exact scores on the eight registered pairs."""

from argparse import ArgumentParser
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

from run_three_query_benchmark import Continuations, Reference, ordered_actions, state_from_record
from additive_factor_acquisition import near_additive_bounds, nominal_gap
from three_query_cells import BOX, integrate_best, integrate_second
from three_query_envelope import ThreeQueryScorer


MARGIN = Q("1e-12")
NO_SHARE = None, None


def conditioned(record, reveal_midpoint):
    current = deepcopy(record)
    current["budget"] = 2
    for side in ("food_a", "food_b"):
        food = current[side]
        food["share_observed"] = True
        if reveal_midpoint:
            midpoint = sum(map(Q, food["share_bounds"])) / 2
            food["share_bounds"] = [str(float(midpoint))]*2
            if Q(food["share_bounds"][0]) != midpoint:
                raise ValueError("The registered midpoint must have an exact decimal representation")
    return current


def evaluate(record):
    scorer = ThreeQueryScorer(record)
    available = scorer.eligible((), NO_SHARE)
    actions = [index for kind, index in available if kind == "factor"]
    if len(actions) < 2:
        return {"status": "fewer_than_two_factor_actions"}
    names = [scorer.action_id(action) for action in available]
    widths, residual, delta = nominal_gap(scorer.coefficients(NO_SHARE), scorer.boxes)
    unavailable_width = sum(width for i, width in enumerate(widths) if i not in actions)
    residual = residual[0]-unavailable_width, residual[1]+unavailable_width
    factor_widths = tuple(widths[i] for i in actions)
    bounds = {name: near_additive_bounds(factor_widths, residual, delta, 2, MARGIN, first=i)
              for i, name in enumerate(names)}
    lower_threshold = max(lo for lo, _ in bounds.values())
    baseline = state_from_record(record)
    reference_actions = ordered_actions(baseline)
    if names != [action.action_id for action in reference_actions]:
        raise ValueError("Eligible action order differs between scorers")
    reference = Reference(baseline, reference_actions, {}, margin=float(MARGIN))
    records = []
    for (name, i), ref in zip(zip(names, actions, strict=True), reference_actions, strict=True):
        curve = integrate_second(scorer._best_last(BOX, (i,), NO_SHARE))
        lower, upper, _ = integrate_best([curve])
        assert lower == upper
        external = Continuations(reference, ref).exact()
        lo, hi = bounds[name]
        records.append({"action": name, "nominal_width": str(widths[i]),
                        "bound": [str(lo), str(hi)], "exact_score": str(lower),
                        "independent_reference": external, "contained": lo <= lower <= hi,
                        "score_difference": abs(float(lower)-external),
                        "excluded": hi < lower_threshold})
    overall = near_additive_bounds(factor_widths, residual, delta, 2, MARGIN)
    return {"status": "complete", "deviation_bound": str(delta),
            "adaptive_gain_bound": str(overall[1]-overall[0]), "actions": records}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    registration = json.loads(args.registration.read_bytes())
    output = []
    for pair in registration["selected"]:
        for regime, midpoint in (("recorded_share_bands", False), ("fixed_midpoint_shares", True)):
            try:
                result = evaluate(conditioned(pair["state"], midpoint))
            except (ArithmeticError, ValueError, AssertionError) as issue:
                result = {"status": "failure", "type": type(issue).__name__, "message": str(issue)}
            output.append({"pair": pair["pair"], "share_state": regime, **result})
    report = {"registration_sha256": sha256(args.registration.read_bytes()).hexdigest(),
              "protocol_sha256": sha256(args.protocol.read_bytes()).hexdigest(), "cases": output}
    with args.report.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    complete = [row for row in output if row["status"] == "complete"]
    actions = [action for row in complete for action in row["actions"]]
    print(f"{len(complete)}/{len(output)} case states completed")
    print(f"{sum(a['contained'] for a in actions)}/{len(actions)} exact scores contained")
    print(f"{sum(a['excluded'] for a in actions)} certified action exclusions")
    print(f"Maximum numerical reference difference: {max((a['score_difference'] for a in actions), default=0):.6g}")
