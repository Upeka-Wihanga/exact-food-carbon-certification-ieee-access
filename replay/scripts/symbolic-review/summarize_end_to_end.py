"""Verify a complete end-to-end receipt and summarize the registered comparisons."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from benchmark_end_to_end import ARMS, CASE_SECONDS, MATCH, MEMORY_BYTES, TRIALS


def range_median(values):
    if not values:
        return None
    return {"min": min(values), "median": median(values), "max": max(values)}


def analyze(registration_bytes, receipt):
    cases = json.loads(registration_bytes)["cases"]
    expected = {(case, arm, repeat) for case in cases for arm in ARMS for repeat in range(1, TRIALS + 1)}
    outcomes = {(run["case"], run["arm"], run["repetition"]): run for run in receipt["runs"]}
    if set(outcomes) != expected or len(receipt["runs"]) != len(expected):
        raise ValueError("The receipt does not account for each registered run exactly once")
    if receipt["registration_sha256"] != sha256(registration_bytes).hexdigest():
        raise ValueError("Registration hash differs")

    for key, outcome in outcomes.items():
        case, arm, _ = key
        if (list(outcome["actions"]) != list(cases[case]["scores"]) or not 0 < outcome["peak_job_commit_bytes"] <= MEMORY_BYTES
                or outcome["wall_ns"] <= 0 or outcome["case_timeout"] and outcome["wall_ns"] < CASE_SECONDS * 10**9):
            raise ValueError(f"Invalid action count or resource measurements for {key}")
        if arm == "analytical" and (not outcome["complete"] or not outcome["agrees"] or any(
                row["absolute_error"] > 2e-10 for row in outcome["actions"].values())):
            raise ValueError(f"Analytical reference failed verification for {key}")
        for action, row in outcome["actions"].items():
            if row["reference"] != cases[case]["scores"][action] or ("score" in row and
                    (row["absolute_error"] != abs(row["reference"] - row["score"]) or
                     (row["absolute_error"] <= MATCH) != (row["status"] == "match"))):
                raise ValueError(f"Invalid score verification for {key} {action}")

    input_pairs = 0
    for case in cases:
        for repeat in range(1, TRIALS + 1):
            direct = outcomes[case, "unpartitioned", repeat]["actions"]
            divided = outcomes[case, "partitioned", repeat]["actions"]
            for action in direct.keys() & divided.keys():
                if "common_event_sha256" not in direct[action] or "common_event_sha256" not in divided[action]:
                    continue
                if direct[action]["common_event_sha256"] != divided[action]["common_event_sha256"]:
                    raise ValueError(f"Different geometry between encodings on {case} {action}")
                input_pairs += 1

    timings, comparisons, all_arms = {}, {}, {}
    for arm in ARMS:
        runs = [row for key, row in outcomes.items() if key[1] == arm]
        finished = [run for run in runs if run["complete"]]
        rows = [entry for run in runs for entry in run["actions"].values()]
        scores = [row for row in rows if "score" in row]
        case_set = {case for case in cases if all(outcomes[case, arm, rep]["complete"] for rep in range(1, TRIALS + 1))}
        all_arms[arm] = case_set
        timings[arm] = {case: median(outcomes[case, arm, rep]["wall_ns"] for rep in range(1, TRIALS + 1)) / 1e9
                        for case in case_set}
        comparisons[arm] = {
            "complete_runs": len(finished), "attempted_runs": len(runs), "cases_complete_both_repetitions": len(case_set),
            "action_statuses": dict(Counter(row["status"] for row in rows)),
            "maximum_absolute_score_error": max((row["absolute_error"] for row in scores), default=None),
            "canonical_choices_agree": sum(run["agrees"] for run in finished),
            "near_tie_cases_complete_at_least_once": len({run["case"] for run in finished if run["near_tie"]}),
            "maximum_conditional_loss_pp": max((run["conditional_loss_pp"] for run in finished), default=None),
            "outer_case_timeouts": sum(run["case_timeout"] for run in runs),
            "wall_all_runs_s": range_median([run["wall_ns"] / 1e9 for run in runs]),
            "wall_complete_runs_s": range_median([run["wall_ns"] / 1e9 for run in finished]),
            "job_commit_all_runs_mib": range_median([run["peak_job_commit_bytes"] / 1024**2 for run in runs]),
        }

    ratios = {}
    for numerator, denominator in (("partitioned", "analytical"), ("unpartitioned", "partitioned"),
                                   ("unpartitioned", "analytical")):
        paired = sorted(all_arms[numerator] & all_arms[denominator])
        ratios[f"{numerator}_over_{denominator}"] = {
            "cases": paired, "wall_ratio": range_median([timings[numerator][case] / timings[denominator][case] for case in paired]),
        }
    return {"registration_sha256": receipt["registration_sha256"], "case_count": len(cases),
            "action_count": sum(len(case["scores"]) for case in cases.values()), "run_count": len(outcomes),
            "common_symbolic_input_hash_matches": input_pairs, "arms": comparisons, "paired_complete_case_timing": ratios,
            "per_case": {case: {arm: [
                {name: outcomes[case, arm, rep].get(name) for name in ("complete", "wall_ns", "peak_job_commit_bytes",
                                "status_counts", "choice", "agrees", "near_tie", "conditional_loss_pp")}
                for rep in range(1, TRIALS + 1)] for arm in ARMS} for case in cases}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "receipt", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summary = analyze(args.registration.read_bytes(), json.loads(args.receipt.read_bytes()))
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_case"}, indent=2))
