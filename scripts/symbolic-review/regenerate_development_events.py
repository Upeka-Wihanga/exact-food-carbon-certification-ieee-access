"""Regenerate the registered six-case symbolic development panel from Provider Replay."""

import argparse
from gzip import decompress
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from regenerate_events import action_lines


def digest(data):
    return sha256(data).hexdigest()


def select(rows):
    eligible = sorted((row for row in rows if "results" in row and max(row["results"]["exact"]["scores"]) > 1e-8),
                      key=lambda row: (len(row["actions"]), row["case"]))
    cuts = [i * len(eligible) // 3 for i in range(4)]
    strata = [eligible[a:b] for a, b in zip(cuts, cuts[1:])]
    selected = [sorted(group, key=lambda row: digest(("fcid-symbolic-development-v1|" + "|".join(row["case"])).encode()))[:2]
                for group in strata]
    if any(len(group) != 2 for group in selected):
        raise ValueError("Insufficient positive-score cases in a stratum")
    return eligible, list(chain.from_iterable(selected))


def regenerate(extraction, output):
    sys.path[:0] = [str(extraction / p) for p in ("src", "scripts/stage26", "scripts")]
    import matched_scoring_benchmark as bench
    from adaptivity_bound import Continuations
    from food_carbon_cert.stage26 import ActionKind
    from two_query_reference import Reference

    current = extraction / "results/current"
    archive = (current / "selective-refinement/states.json.gz").read_bytes()
    rows = json.loads(decompress(archive))["FCID"]
    eligible, selected = select(rows)
    compact = extraction / "compact-inputs"
    inputs = (extraction / "data/raw/Recipes_WWEIA_FCID_0510.csv", compact / "fcid-pair-index.csv", compact / "factors.csv")
    bench.INPUTS = inputs
    previous = json.loads((current / "coverage-followup/fcid-confirmation/design.json").read_bytes())
    matched = json.loads((current / "coverage-followup/matched/design.json").read_bytes())
    excluded = set(chain.from_iterable(previous["development_ids"] + previous["heldout_ids"] +
                                      [row["food_ids"] for row in matched["cases"] if row["source"] == "FCID"]))
    cohort, _ = bench.fcid_states(10_000)
    fresh = {}
    for _, _, state in cohort:
        pair = state.food_a.recipe_id, state.food_b.recipe_id
        if excluded.isdisjoint(pair):
            fresh[pair] = state
    if [list(p) for p in list(fresh)[:240]] != [row["case"] for row in rows]:
        raise ValueError("Reconstructed FCID development cohort differs from archive")

    lines, references, cases = [], {}, {}
    for row in selected:
        pair = tuple(row["case"])
        state = fresh[pair]
        actions = bench.ordered_actions(state)
        label = "-".join(pair)
        cases[label] = {"recipe_ids": list(pair), "actions": row["actions"],
                        "factor_actions": sum(a.kind is ActionKind.FACTOR for a in actions),
                        "archived_selected": row["results"]["exact"]["selected"]}
        if [a.action_id for a in actions] != row["actions"]:
            raise ValueError(f"Action order differs on {label}")
        reference = Reference(state, actions, bench.share_law(state, .5))
        for action, archived_score in zip(actions, row["results"]["exact"]["scores"], strict=True):
            start = perf_counter_ns()
            continuations = Continuations(reference, action)
            score = continuations.exact()
            elapsed = perf_counter_ns() - start
            if abs(score - archived_score) > 2e-10:
                raise ValueError(f"Reference replay differs on {label}/{action.action_id}")
            name = f"{label}/{action.action_id}"
            references[name] = [score, elapsed]
            lines.extend(action_lines(name, continuations, action.kind is ActionKind.FACTOR))

    output.mkdir()
    events = ("\n".join(lines) + "\n").encode()
    (output / "pilot-events.tsv").write_bytes(events)
    (output / "pilot-reference.json").write_text(json.dumps(references, indent=2) + "\n", encoding="utf-8")
    registration = {"archived_result_sha256": digest(archive), "eligible_positive_cases": len(eligible),
                    "cases": cases, "action_count": len(references), "event_sha256": digest(events),
                    "input_sha256": {p.name: digest(p.read_bytes()) for p in inputs}}
    (output / "development-registration.json").write_text(json.dumps(registration, indent=2) + "\n", encoding="utf-8")
    print(f"Registered {len(cases)} cases and {len(references)} actions from {len(eligible)} eligible cases.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extraction", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    regenerate(args.extraction.resolve(), args.output.resolve())
