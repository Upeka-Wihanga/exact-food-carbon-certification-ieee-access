"""Independently enclose the largest first-choice losses from ignoring dependence."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from audit_nonuniform_disagreements import WeightedCellAudit, benchmark
from food_carbon_cert.stage26 import ActionKind


class ConditionalCellAudit(WeightedCellAudit):
    def __init__(self, state, actions, atoms, size, rho):
        super().__init__(state, actions, atoms, size, ((0., 1., 1.),))
        bands = np.arange(size) >= size // 2
        self.conditional_mass = np.where(bands[:, None] == bands, 1 + rho, 1 - rho) / size

    def score(self, first):
        if first is None:
            return np.zeros(2)
        if first.kind is ActionKind.SHARE:
            return super().score(first)
        initial = (first, None)
        best = np.asarray(self.event(initial), dtype=float)
        for second in self.actions:
            if second == first:
                continue
            if second.kind is ActionKind.FACTOR:
                event = np.asarray(self.event(initial, (second, None)))
                next_value = np.einsum("bij,ij->bi", event, self.conditional_mass)
            else:
                next_value = sum(weight * np.asarray(self.event(initial, (second, atom)))
                                 for atom, weight in self.atoms[second.acquisition.side])
            best = np.maximum(best, next_value)
        return best.mean(axis=1)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    parent = benchmark.ROOT / "results/current/correlated-factor-scoring"
    protocol, cohort = benchmark.protocol()
    states = dict(zip(map(tuple, protocol["pair_ids"]), [s for _, _, s in cohort], strict=True))
    rows = json.loads((parent / "result.json").read_bytes())["rows"]
    plans = []
    for column, rho in ((1, .25), (2, .75)):
        candidates = []
        for row in rows:
            old, new = row["choices"][0], row["choices"][column]
            if old == new:
                continue
            values = [row["scores"][column][i] if i is not None else 0.
                      for i in (new, old)]
            candidates.append({"pair": row["pair"], "rho": rho, "new": new,
                               "old": old, "scores": values, "loss": values[0] - values[1]})
        plans.extend(sorted(candidates, key=lambda r: (-r["loss"], r["pair"]))[:3])
    paths = (Path(__file__), parent / "result.json", parent / "design.json")
    design = {"plans": plans, "cells": [256, 512], "threshold": 1e-8,
              "hashes": {p.resolve().relative_to(benchmark.ROOT).as_posix():
                         benchmark.common.sha256_file(p) for p in paths}}
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        benchmark.common.dump(receipt, design)
        return
    if json.loads(receipt.read_bytes()) != design:
        raise ValueError("Dependent-law audit registration changed")
    records = []
    for entry in plans:
        state = states[tuple(entry["pair"])]
        actions = benchmark.common.ordered_actions(state)
        atoms = benchmark.common.share_law(state, .5)
        history = []
        for cells in design["cells"]:
            audit = ConditionalCellAudit(state, actions, atoms, cells, entry["rho"])
            intervals = [audit.score(actions[i] if i is not None else None)
                         for i in (entry["new"], entry["old"])]
            if any(not lo - 2e-9 <= value <= hi + 2e-9
                   for value, (lo, hi) in zip(entry["scores"], intervals, strict=True)):
                raise ValueError("Dependent-law score escaped the independent enclosure")
            lower = float(intervals[0][0] - intervals[1][1])
            upper = float(intervals[0][1] - intervals[1][0])
            history.append({"cells": cells, "interval_pp": [100 * lower, 100 * upper]})
            if lower > design["threshold"] or upper < -design["threshold"]:
                break
        records.append(entry | {"bounds": history, "confirmed": lower > design["threshold"]})
    benchmark.common.dump(args.output / "result.json", {"records": records})
    print([(r["rho"], r["confirmed"], r["bounds"][-1]["interval_pp"]) for r in records])


if __name__ == "__main__":
    main()
