"""Freeze the end-to-end case inputs without running either scorer."""

import argparse
from gzip import decompress
from itertools import chain
import json
from pathlib import Path
import sys

from regenerate_development_events import digest, select


FEATURES = ("actions", "commodities", "event_rows")
SALT = "fcid-end-to-end-v1|"


def encode_food(food):
    return {
        "recipe_id": food.recipe_id, "factor_keys": food.factor_keys,
        "selected_rank": food.selected_rank, "share_observed": food.share_observed,
        "share_bounds": [str(food.share_interval.lower), str(food.share_interval.upper)],
    }


def encode_state(state):
    return {
        "food_a": encode_food(state.food_a), "food_b": encode_food(state.food_b),
        "factor_intervals": {key: [box.lower, box.upper] for key, box in sorted(state.factor_intervals.items())},
        "observed_factor_keys": sorted(state.observed_factor_keys),
        "budget": state.budget, "spent": state.spent,
    }


def selection(census):
    selected = {}
    for feature in FEATURES:
        sorted_ids = sorted(census, key=lambda case: (census[case][feature], case))
        cuts = [i * len(sorted_ids) // 4 for i in range(5)]
        for group, (left, right) in enumerate(zip(cuts, cuts[1:]), 1):
            members = sorted_ids[left:right]
            case = min((case for case in members if case not in selected),
                       key=lambda case: digest((SALT + case.replace("-", "|")).encode()))
            selected[case] = {"feature": feature, "quartile": group}
    return selected


def register(extraction, protocol, output):
    sys.path[:0] = [str(extraction / name) for name in ("src", "scripts/stage26", "scripts")]
    import matched_scoring_benchmark as bench
    from adaptivity_bound import Continuations
    from two_query_reference import Reference

    current = extraction / "results/current"
    archive = (current / "selective-refinement/states.json.gz").read_bytes()
    rows = json.loads(decompress(archive))["FCID"]
    eligible, used = select(rows)
    used_ids = {tuple(row["case"]) for row in used}
    paths = (extraction / "data/raw/Recipes_WWEIA_FCID_0510.csv", extraction / "compact-inputs/fcid-pair-index.csv",
             extraction / "compact-inputs/factors.csv")
    bench.INPUTS = paths
    previous = json.loads((current / "coverage-followup/fcid-confirmation/design.json").read_bytes())
    matched = json.loads((current / "coverage-followup/matched/design.json").read_bytes())
    excluded = set(chain.from_iterable(previous["development_ids"] + previous["heldout_ids"] +
                                      [row["food_ids"] for row in matched["cases"] if row["source"] == "FCID"]))
    sources, _ = bench.fcid_states(10_000)
    fresh = {(state.food_a.recipe_id, state.food_b.recipe_id): state for _, _, state in sources
             if excluded.isdisjoint((state.food_a.recipe_id, state.food_b.recipe_id))}
    if [list(pair) for pair in list(fresh)[:240]] != [row["case"] for row in rows]:
        raise ValueError("Reconstructed cohort differs from the registered archive")

    census, states, expected = {}, {}, {}
    for row in eligible:
        pair = tuple(row["case"])
        if pair in used_ids:
            continue
        state = fresh[pair]
        actions = bench.ordered_actions(state)
        action_ids = [action.action_id for action in actions]
        scores = row["results"]["exact"]["scores"]
        if action_ids != row["actions"] or len(scores) != len(actions) or state.remaining_budget != 2:
            raise ValueError(f"Unexpected action or budget metadata for {pair}")
        reference = Reference(state, actions, bench.share_law(state, .5))
        rows_per_action = []
        for action in actions:
            continuations = Continuations(reference, action)
            rows_per_action.append(sum(len(region.offsets) for atoms in continuations.rows for option in atoms
                                       for event, _ in option for region in event.directions))
        case = "-".join(pair)
        states[case] = encode_state(state)
        expected[case] = dict(zip(action_ids, scores, strict=True))
        census[case] = {"actions": len(actions), "event_rows": sum(rows_per_action),
                        "commodities": len(state.food_a.factor_keys) + len(state.food_b.factor_keys),
                        "event_rows_by_action": dict(zip(action_ids, rows_per_action, strict=True))}

    selected = selection(census)
    output.mkdir()
    cases = {}
    for case, metadata in selected.items():
        contents = (json.dumps(states[case], indent=2) + "\n").encode()
        (output / f"{case}.json").write_bytes(contents)
        cases[case] = metadata | census[case] | {"state_sha256": digest(contents), "scores": expected[case]}
    receipt = {"protocol_sha256": digest(protocol.read_bytes()), "archive_sha256": digest(archive),
               "source_sha256": {path.name: digest(path.read_bytes()) for path in paths},
               "excluded_previous_panel": [list(pair) for pair in sorted(used_ids)],
               "census": census, "cases": cases}
    (output / "registration.json").write_bytes((json.dumps(receipt, indent=2) + "\n").encode())
    print(f"Registered {len(cases)} cases from {len(census)} candidates with {sum(v['actions'] for v in cases.values())} actions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("extraction", "protocol", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    register(args.extraction.resolve(), args.protocol.resolve(), args.output.resolve())
