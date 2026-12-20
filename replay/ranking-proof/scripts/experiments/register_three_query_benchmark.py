"""Register the FCID three-query cases without running any policy scorer."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

from benchmark_ranking_evidence import digest, workload


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "scripts/symbolic-review"))

from audit_fcid_two_query import ordered_actions
from food_carbon_cert.certification import Decision
from food_carbon_cert.stage26 import certify_stage26_state
from register_end_to_end import encode_state


def register(provider, old_panel, destination):
    protocol = PROJECT / "docs/research/three-query-benchmark-protocol.md"
    states, _, inputs = workload(provider)
    panel = json.loads(old_panel.read_bytes())["cases"]
    panel_recipes = {food for case in panel for food in case.split("-")}
    confirmation = provider / "results/current/coverage-followup/fcid-confirmation/design.json"
    heldout = {food for pair in json.loads(confirmation.read_bytes())["heldout_ids"] for food in pair}
    excluded = panel_recipes | heldout
    census = []
    prospective = {}
    for _, group, initial in states:
        state = replace(initial, budget=3)
        pair = state.food_a.recipe_id, state.food_b.recipe_id
        row = {"pair": pair, "group": group}
        if excluded.intersection(pair):
            row["exclusion"] = "prior_panel_or_holdout_recipe"
        else:
            actions = ordered_actions(state)
            row["action_ids"] = [action.action_id for action in actions]
            row["ingredients"] = len(state.food_a.factor_keys) + len(state.food_b.factor_keys)
            if len(actions) < 3:
                row["exclusion"] = "fewer_than_three_actions"
            elif certify_stage26_state(state).decision is not Decision.ABSTAIN:
                row["exclusion"] = "initial_certificate"
            else:
                prospective[pair] = encode_state(state)
        census.append(row)

    eligible = sorted((row for row in census if "exclusion" not in row),
                      key=lambda row: (len(row["action_ids"]), row["ingredients"], row["pair"]))
    selected = []
    used = set()
    for j in range(4):
        low, high = (j * len(eligible)) // 4, ((j + 1) * len(eligible)) // 4
        stratum = sorted(eligible[low:high],
                         key=lambda row: sha256(("fcid-three-query-v1|" + "|".join(row["pair"])).encode()).hexdigest())
        choices = []
        for row in stratum:
            if not used.intersection(row["pair"]):
                choices.append(row | {"quartile": j + 1, "state": prospective[row["pair"]]})
                used.update(row["pair"])
                if len(choices) == 2:
                    break
        selected.extend(choices)

    manifest = {"protocol_sha256": digest(protocol), "prior_panel_sha256": digest(old_panel),
                "registration_code_sha256": digest(Path(__file__)),
                "provider_input_sha256": {path.relative_to(provider).as_posix(): digest(path) for path in inputs},
                "excluded_panel_recipes": sorted(panel_recipes),
                "excluded_holdout_recipes": sorted(heldout),
                "census": census, "selected": selected}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(manifest, out, indent=2)
        out.write("\n")
    print(f"Registered {len(selected)} pairs from {len(eligible)} eligible pairs")
    for row in selected:
        print(row["quartile"], *row["pair"], len(row["action_ids"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("provider", "old_panel", "destination"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    register(args.provider.resolve(), args.old_panel.resolve(), args.destination.resolve())
