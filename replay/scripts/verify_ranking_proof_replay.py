"""Compare the substantive outcomes of a ranking-proof benchmark replay."""

from argparse import ArgumentParser
import json
from pathlib import Path


def read(directory, name):
    return json.loads((directory / name).read_bytes())


def substantive(row):
    return {key: value for key, value in row.items() if not key.endswith("_ns")}


def verify(reference, replay):
    if read(reference, "registration.json") != read(replay, "registration.json"):
        raise ValueError("Registration differs")
    expected = read(reference, "cases.json")
    actual = read(replay, "cases.json")
    if len(expected) != len(actual):
        raise ValueError("Case counts differ")
    for index, (old, new) in enumerate(zip(expected, actual, strict=True), 1):
        if substantive(old) != substantive(new):
            raise ValueError(f"Substantive recording differs for case {index}")
    original = read(reference, "summary.json")
    measured = read(replay, "summary.json")
    for field in ("cases", "status_counts", "certified", "verified", "availability",
                  "proof_bytes", "proof_nodes", "pilot_cases_matched"):
        if original[field] != measured[field]:
            raise ValueError(f"Summary field differs: {field}")
    if [substantive(row) for row in original["stress"]] != [substantive(row) for row in measured["stress"]]:
        raise ValueError("Stress case results differ")
    return {"cases_matched": len(actual), "verified": measured["verified"],
            "stress_cases_matched": len(measured["stress"]),
            "proof_size_median_bytes": measured["proof_bytes"]["median"],
            "replay_paired_median_verify_over_numeric": measured["paired_median_verify_over_numeric"]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.reference, args.replay), indent=2))
