"""Check replay receipts against the original registration and scores."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from summarize_three_query_benchmark import summarize


def read(path):
    return json.loads(path.read_bytes())


def compare(registration, baseline, replay):
    registration_sha = sha256(registration.read_bytes()).hexdigest()
    cases = read(registration)["selected"]
    checks = {"jointly_completed": 0, "envelope_scores_identical": 0, "reference_scores_agree": 0,
              "matching_incomplete": 0, "status_changes": [], "missing_replay": 0,
              "warnings_changed": [], "case_decisions_identical": 0, "case_decisions_changed": []}
    for case in cases:
        pair = case["pair"]
        for i, action in enumerate(case["action_ids"]):
            for arm in ("envelope", "reference"):
                name = f"{'-'.join(pair)}-{i:02}-{arm}.json"
                before = read(baseline / name)
                if not (replay / name).is_file():
                    checks["missing_replay"] += 1
                    continue
                after = read(replay / name)
                for row in (before, after):
                    if (row["registration_sha256"], row["pair"], row["action"], row["arm"]) != (
                            registration_sha, pair, action, arm):
                        raise ValueError(f"Receipt identity mismatch in {name}")
                if before["status"] != after["status"]:
                    checks["status_changes"].append({"receipt": name, "before": before["status"],
                                                     "after": after["status"]})
                elif before["status"] != "complete":
                    checks["matching_incomplete"] += 1
                else:
                    checks["jointly_completed"] += 1
                    original = {key: v for key, v in before["scores"].items() if key != "compute_seconds"}
                    result = {key: v for key, v in after["scores"].items() if key != "compute_seconds"}
                    if arm == "envelope":
                        if original != result:
                            raise ValueError(f"Envelope score or geometry changed in {name}")
                        checks["envelope_scores_identical"] += 1
                    else:
                        if original["warnings"] != result["warnings"]:
                            checks["warnings_changed"].append(name)
                        for key in ("coarse", "fine", "midpoint"):
                            if abs(original[key] - result[key]) > 2e-7:
                                raise ValueError(f"Reference score changed in {name}: {key}")
                        checks["reference_scores_agree"] += 1
    original_summary = summarize(registration, baseline)
    replay_summary = summarize(registration, replay)
    fields = ("order", "eligible_choices", "midpoint_canonical_choice", "midpoint_loss_resolved")
    for original, result in zip(original_summary["cases"], replay_summary["cases"], strict=True):
        if any(action[arm]["status"] == "pending" for action in result["actions"] for arm in ("envelope", "reference")):
            continue
        before = {field: original.get(field) for field in fields}
        after = {field: result.get(field) for field in fields}
        if before == after:
            checks["case_decisions_identical"] += 1
        else:
            checks["case_decisions_changed"].append({"pair": original["pair"], "before": before, "after": after})
    return checks


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for option in ("registration", "baseline", "replay"):
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.registration, args.baseline, args.replay), indent=2))
