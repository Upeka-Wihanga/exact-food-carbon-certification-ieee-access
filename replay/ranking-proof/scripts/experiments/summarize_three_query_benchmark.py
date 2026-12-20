"""Check paired three-query receipts and retain unresolved and censored comparisons."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


SCORE_TOLERANCE = 2e-7
ORDER_TOLERANCE = 4e-7
ARMS = ("envelope", "reference")


def read(path):
    return json.loads(path.read_bytes())


def choices(scores, tolerance):
    best = max(scores.values())
    return [action for action, value in scores.items() if best-value <= tolerance]


def summarize(registration_path, receipts):
    registration = read(registration_path)
    registration_hash = sha256(registration_path.read_bytes()).hexdigest()
    cases = []
    counts = Counter()
    times = {arm: [] for arm in ARMS}
    paired_times = []
    for case in registration["selected"]:
        pair = case["pair"]
        report = {"pair": pair, "quartile": case["quartile"], "actions": []}
        scores = {arm: {} for arm in (*ARMS, "midpoint")}
        for i, action in enumerate(case["action_ids"]):
            row = {"action": action}
            for arm in ARMS:
                path = receipts / f"{'-'.join(pair)}-{i:02}-{arm}.json"
                if not path.exists():
                    row[arm] = {"status": "pending"}
                    counts[arm, "pending"] += 1
                    continue
                result = read(path)
                if (result["registration_sha256"], result["pair"], result["action"], result["arm"]) != (
                        registration_hash, pair, action, arm):
                    raise ValueError(f"Receipt identity differs from registration for {path}")
                row[arm] = {key: result[key] for key in ("status", "scores", "stderr", "wall_seconds") if key in result}
                counts[arm, result["status"]] += 1
                if result["status"] == "complete":
                    times[arm].append(result["wall_seconds"])
            if all(row[arm]["status"] == "complete" for arm in ARMS):
                a, b = (row[arm]["scores"] for arm in ARMS)
                if not 0 <= a["lower"] <= a["upper"] <= 1 or not 0 <= b["fine"] <= 1 + 1e-12:
                    raise ValueError(f"Score outside probability bounds for {pair} {action}")
                row["paired_absolute_error"] = max(0, a["lower"]-b["fine"], b["fine"]-a["upper"])
                row["numerical_inconclusive"] = bool(b["warnings"]) or abs(b["coarse"]-b["fine"]) > SCORE_TOLERANCE
                row["match"] = not row["numerical_inconclusive"] and row["paired_absolute_error"] <= SCORE_TOLERANCE
                counts["pairs", "complete"] += 1
                counts["pairs", "matched"] += row["match"]
                counts["pairs", "inconclusive"] += row["numerical_inconclusive"]
                paired_times.append(row["reference"]["wall_seconds"] / row["envelope"]["wall_seconds"])
                scores["reference"][action] = b["fine"]
                scores["envelope"][action] = (a["lower"] + a["upper"]) / 2
                scores["midpoint"][action] = b["midpoint"]
            report["actions"].append(row)
        if all(row.get("match") for row in report["actions"]):
            report["eligible_choices"] = {arm: choices(values, ORDER_TOLERANCE) for arm, values in scores.items()}
            a, b, g = (report["eligible_choices"][name] for name in (*ARMS, "midpoint"))
            report["order"] = ("match" if len(a) == len(b) == 1 and a == b else
                               "near_tie" if set(a).intersection(b) else "disagreement")
            # For the grid, evaluate a canonical choice at its own numerical tie tolerance.
            grid = choices(scores["midpoint"], 1e-12)[0]
            score = scores["reference"][grid]
            report["midpoint_canonical_choice"] = grid
            report["midpoint_loss_pp"] = 100*(max(scores["reference"].values()) - score)
            report["midpoint_loss_resolved"] = grid not in b and len(b) == 1
        else:
            report["order"] = "incomplete_or_unverified"
        cases.append(report)

    return {"registration_sha256": registration_hash, "pairs": len(cases),
            "registered_actions": sum(len(case["actions"]) for case in cases),
            "counts": {f"{arm}_{status}": count for (arm, status), count in sorted(counts.items())},
            "order_counts": dict(Counter(case["order"] for case in cases)),
            "largest_matched_error": max((row["paired_absolute_error"] for case in cases for row in case["actions"]
                                         if row.get("match")), default=None),
            "median_completed_wall_seconds": {arm: median(t) if t else None for arm, t in times.items()},
            "median_reference_over_envelope_wall_ratio": median(paired_times) if paired_times else None,
            "cases": cases}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "receipts", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = summarize(args.registration, args.receipts)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=2))
