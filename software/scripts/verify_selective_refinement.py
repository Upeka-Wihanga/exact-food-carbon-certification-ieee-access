"""Compare substantive selective-refinement outputs across registered replays."""

from argparse import ArgumentParser
import gzip
import json
from pathlib import Path


TIMING_FIELDS = {"seconds", "seconds_by_pass", "median_reduction_pct", "passes", "environment"}


def substantive(value):
    if isinstance(value, dict):
        return {key: substantive(item) for key, item in value.items()
                if key not in TIMING_FIELDS}
    if isinstance(value, list):
        return [substantive(item) for item in value]
    return value


def read_states(folder):
    with gzip.open(folder / "states.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


def read_json(folder, name):
    return json.loads((folder / name).read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    for name, reader in (
        ("design", lambda folder: read_json(folder, "design.json")),
        ("states", read_states),
        ("summary", lambda folder: read_json(folder, "summary.json")),
    ):
        if substantive(reader(args.original)) != substantive(reader(args.replay)):
            raise SystemExit(f"{name} differs from the registered primary run")
    print("Design, scores, enclosures, selected actions and work counts match.")
