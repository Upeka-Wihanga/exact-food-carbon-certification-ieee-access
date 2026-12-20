"""Compare a rerun to the recorded benchmark without demanding identical timings."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from benchmark_end_to_end import ARMS, MATCH


def verify(registration_bytes, main, replay):
    registration = json.loads(registration_bytes)
    if sha256(registration_bytes).hexdigest() != main["registration_sha256"] or main["registration_sha256"] != replay["registration_sha256"]:
        raise ValueError("The benchmark and replay do not use the same normalized inputs")
    original_runs = {(run["case"], run["arm"], run["repetition"]): run for run in main["runs"]}
    repeats = replay["trials"]
    keys = {(case, arm, index + 1) for case in registration["cases"] for arm in ARMS for index in range(repeats)}
    new_runs = {(run["case"], run["arm"], run["repetition"]): run for run in replay["runs"]}
    if len(new_runs) != len(replay["runs"]) or set(new_runs) != keys or not keys <= original_runs.keys():
        raise ValueError("Missing or duplicate registered replay runs")

    comparisons = Counter()
    status_changes = []
    case_completion_changes = []
    for key, new in new_runs.items():
        old = original_runs[key]
        if list(old["actions"]) != list(new["actions"]) or list(new["actions"]) != list(registration["cases"][key[0]]["scores"]):
            raise ValueError(f"Action order changed for {key}")
        if old["complete"] and new["complete"]:
            if any(old[field] != new[field] for field in ("choice", "reference_choice", "near_tie", "conditional_loss_pp")):
                raise ValueError(f"Complete decision, tie or loss changed for {key}")
            comparisons["complete_choices"] += 1
        if old["complete"] != new["complete"]:
            case_completion_changes.append([*key, old["complete"], new["complete"]])
        for action, before in old["actions"].items():
            after = new["actions"][action]
            if before["reference"] != after["reference"]:
                raise ValueError(f"Reference changed for {key} {action}")
            hashes = ("common_event_sha256", "encoded_sha256", "encoded_intervals")
            if all(field in before and field in after for field in hashes):
                if any(before[field] != after[field] for field in hashes):
                    raise ValueError(f"Symbolic geometry changed for {key} {action}")
                comparisons["symbolic_action_encodings"] += 1
            if "score" in before and "score" in after:
                if abs(before["score"] - after["score"]) > MATCH:
                    raise ValueError(f"Returned score changed outside tolerance for {key} {action}")
                comparisons["scores_returned_in_both_runs"] += 1
            if before["status"] != after["status"]:
                status_changes.append([*key, action, before["status"], after["status"]])
    return {"replayed_case_arm_runs": len(new_runs), "registration_sha256": replay["registration_sha256"],
            "comparisons": dict(comparisons), "case_completion_changes": case_completion_changes,
            "action_status_changes": status_changes,
            "scope": "Normalized state hashes, available encodings and scores, and fully observed choices. Resource cutoffs can change on repeat, so status changes are preserved. Timing and memory are measured anew."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "original", "replay", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = verify(args.registration.read_bytes(), json.loads(args.original.read_bytes()), json.loads(args.replay.read_bytes()))
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
