"""Refine the largest unresolved losses from each frozen FCID grid arm."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import reaudit_grid_disagreements as prior


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _, rows, cases = prior.inputs()
    original = prior.ROOT / "results/current/grid-disagreement-reaudit/result.json"
    previous = json.loads(original.read_bytes())
    selected = {}
    for method in prior.METHODS:
        candidates = [(record["pair"], record["methods"][method]["direct_loss_pp"])
                      for record in previous["records"]
                      if method in record["methods"]
                      and record["methods"][method]["classification"] == "unresolved"]
        selected[method] = [pair for pair, _ in sorted(
            candidates, key=lambda item: (-item[1], item[0]))[:3]]
    sources = (Path(__file__), original, Path(prior.__file__),
               prior.ORIGINAL / "design.json", prior.ORIGINAL / "states.json.gz",
               prior.ROOT / "scripts/stage26/verify_fcid_enclosures.py")
    design = {
        "selection": "Three largest previously unresolved direct-reference losses per method",
        "source_hashes": {p.resolve().relative_to(prior.ROOT).as_posix():
                          prior.benchmark.common.sha256_file(p) for p in sources},
        "cells_per_axis": [512, 1024],
        "loss_probability": prior.LOSS,
        "selected": selected,
    }
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True, exist_ok=True)
        if receipt.exists():
            raise FileExistsError(receipt)
        prior.benchmark.common.dump(receipt, design)
        return
    if json.loads(receipt.read_bytes()) != design:
        raise ValueError("Refinement registration changed")
    prior.CELLS = tuple(design["cells_per_axis"])
    started = perf_counter()
    records = []
    for row, (_, _, state) in zip(rows, cases, strict=True):
        methods = [method for method, pairs in selected.items() if row["case"] in pairs]
        if methods:
            records.append({"pair": row["case"], "methods": prior.audit_case(row, state, methods)})
            print(f"Refined {len(records)} recipe states", flush=True)
    if sum(len(record["methods"]) for record in records) != sum(map(len, selected.values())):
        raise ValueError("Refinement missed registered comparisons")
    results = [result["classification"] for record in records
               for result in record["methods"].values()]
    report = {"counts": {key: results.count(key) for key in
                         ("confirmed", "unresolved", "contradicted", "check_failed")},
              "runtime_seconds": perf_counter() - started, "records": records}
    prior.benchmark.common.dump(args.output / "result.json", report)
    print(report["counts"])
    if report["counts"]["check_failed"]:
        raise SystemExit("Enclosure check failed")


if __name__ == "__main__":
    main()
