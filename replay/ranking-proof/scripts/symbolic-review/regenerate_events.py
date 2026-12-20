"""Export matched event constraints from a verified Provider Replay extraction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns


def event_fields(event, weight, first_factor):
    dimension = event.directions[0].slopes.shape[1]
    regions = []
    for region in event.directions:
        rows = ["region"]
        for offset, slope in zip(region.offsets, region.slopes, strict=True):
            x = float(slope[0]) if first_factor else 0.0
            y = float(slope[-1]) if dimension > int(first_factor) else 0.0
            rows.append(f"{x},{y},{float(offset)}")
        regions.append(";".join(rows))
    return "\t".join(["event", str(dimension), str(weight), *regions])


def action_lines(name, continuations, first_factor):
    lines = [f"action\t{name}\t{int(first_factor)}"]
    weights = [1.0] if first_factor else continuations.weights
    for row, weight in zip(continuations.rows, weights, strict=True):
        lines.append(f"row\t{weight}")
        for terms in row:
            lines.append("option")
            lines.extend(event_fields(event, mass, first_factor) for event, mass in terms)
            lines.append("endoption")
        lines.append("endrow")
    lines.append("end")
    return lines


def write_inputs(extraction, output, pairs):
    sys.path[:0] = [str(extraction / p) for p in ("src", "scripts/stage26", "scripts")]
    import audit_fcid_two_query as audit
    from adaptivity_bound import Continuations
    from food_carbon_cert.stage26 import ActionKind
    from two_query_reference import Reference

    source = extraction / "historical-replay/fcid-two-query"
    inputs = (extraction / "data/raw/Recipes_WWEIA_FCID_0510.csv",
              extraction / "compact-inputs/fcid-pair-index.csv",
              extraction / "compact-inputs/factors.csv")
    audit.INPUTS = inputs
    registration = json.loads((source / "registration.json").read_bytes())
    registered = {p["pair_id"]: p for p in registration["selected"]}
    historical = json.loads((source / "scores.json").read_bytes())["pairs"]
    historical_scores = {p["pair_id"]: p["scores"] for p in historical}
    states, _, _ = audit.eligible_states()
    lines, scores = [], {}
    for pair in pairs:
        state, actions = states[pair]
        reference = Reference(state, actions, audit.share_atoms(state))
        expected_actions = registered[pair]["action_ids"]
        if [a.action_id for a in actions] != expected_actions:
            raise ValueError(f"Action order differs for pair {pair}")
        expected_scores = historical_scores[pair]
        for action, expected in zip(actions, expected_scores, strict=True):
            continuations = Continuations(reference, action)
            start = perf_counter_ns()
            score = continuations.exact()
            elapsed = perf_counter_ns() - start
            if abs(score - expected["reference"]) > 2e-10:
                raise ValueError(f"Reference score differs for pair {pair}, action {action.action_id}")
            name = f"{pair}/{action.action_id}"
            scores[name] = [score, elapsed]
            lines.extend(action_lines(name, continuations, action.kind is ActionKind.FACTOR))
    output.mkdir()
    events = output / "pilot-events.tsv"
    events.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (output / "pilot-reference.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    manifest = {"pairs": pairs, "actions": len(scores), "event_sha256": sha256(events.read_bytes()).hexdigest(),
                "input_hashes": {path.name: sha256(path.read_bytes()).hexdigest() for path in inputs}}
    (output / "event-receipt.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extraction", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pairs", nargs="+", type=int, default=[7, 3, 2])
    args = parser.parse_args()
    write_inputs(args.extraction.resolve(), args.output.resolve(), args.pairs)
