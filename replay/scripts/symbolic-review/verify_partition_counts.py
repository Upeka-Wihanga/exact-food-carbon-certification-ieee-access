"""Verify the structural partition bound on every development action."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from run_partitioned_case import partition


def verify(events, receipt):
    event_bytes = events.read_bytes()
    if sha256(event_bytes).hexdigest() != receipt["registration"]["event_sha256"]:
        raise ValueError("Events do not match the registered run")
    bounds = {}
    for content in event_bytes.decode("utf-8").split("action\t")[1:]:
        head = content.splitlines()[0].split("\t")
        name, factor_first = head[0], head[1] == "1"
        upper = 1
        if factor_first:
            for line in content.splitlines():
                fields = line.split("\t")
                if fields[0] == "event":
                    for region in fields[3:]:
                        upper += region.count(";") + 4 if fields[1] == "2" else 2
        _, intervals = partition("action\t" + content, name)
        count = len(intervals)
        if count > upper or count != receipt["actions"][name]["encoded_intervals"]:
            raise ValueError(f"Partition count failed for {name}")
        bounds[name] = {"intervals": count, "upper": upper, "factor_first": factor_first}
    if set(bounds) != set(receipt["actions"]):
        raise ValueError("Action coverage in structural check differs")
    return bounds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bounds = verify(args.events, json.loads(args.receipt.read_bytes()))
    args.output.write_text(json.dumps(bounds, indent=2) + "\n", encoding="utf-8")
    print(f"Verified the partition bound for all {len(bounds)} registered actions.")
