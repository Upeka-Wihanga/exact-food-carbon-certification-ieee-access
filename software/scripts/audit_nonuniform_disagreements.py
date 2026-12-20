"""Independently bound action losses caused by uniform scoring under a tilted law."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmark_nonuniform_two_query import LAWS, benchmark
from food_carbon_cert.stage26 import ActionKind
from verify_fcid_enclosures import CellAudit


class WeightedCellAudit(CellAudit):
    def __init__(self, state, actions, atoms, size, bands):
        super().__init__(state, actions, atoms, size)
        edges = np.arange(size + 1) / size
        self.mass = sum(density * np.maximum(0., np.minimum(edges[1:], hi) -
                                            np.maximum(edges[:-1], lo))
                        for lo, hi, density in bands)
        np.testing.assert_allclose(self.mass.sum(), 1., atol=1e-14, rtol=0)

    def score(self, first):
        if first is None:
            return np.zeros(2)
        factor_first = first.kind is ActionKind.FACTOR
        outcomes = ((None, 1.),) if factor_first else self.atoms[first.acquisition.side]
        total = np.zeros(2)
        for value, weight in outcomes:
            initial = (first, value)
            best = np.asarray(self.event(initial), dtype=float)
            for second in self.actions:
                if second == first:
                    continue
                if second.kind is ActionKind.FACTOR:
                    continuation = np.asarray(self.event(initial, (second, None))) @ self.mass
                else:
                    continuation = sum(prob * np.asarray(self.event(initial, (second, atom)))
                                       for atom, prob in self.atoms[second.acquisition.side])
                best = np.maximum(best, continuation)
            total += weight * (best @ self.mass if factor_first else best)
        return total


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    folder = benchmark.ROOT / "results/current/nonuniform-two-query-local"
    source = folder / "result.json"
    scores = json.loads(source.read_bytes())["records"]["FCID"]
    original, cases = benchmark.protocol()
    states = dict(zip(map(tuple, original["pair_ids"]), [state for _, _, state in cases], strict=True))
    active = [(pair, state) for pair, state in states.items()
              if not benchmark.common.state_value(state).certified
              and benchmark.common.ordered_actions(state)]
    plans = {}
    for law in tuple(LAWS)[1:]:
        ordered = []
        for row, (pair, state) in zip(scores, active, strict=True):
            if row["actions"] != [action.action_id for action in benchmark.common.ordered_actions(state)]:
                raise ValueError("Weighted scores differ from registered pair order")
            old = row["laws"]["uniform"]["envelope"]["selected"]
            current = row["laws"][law]["envelope"]
            new = current["selected"]
            if old == new:
                continue
            values = [current["scores"][i] if i is not None else 0. for i in (new, old)]
            ordered.append({"case": list(pair), "new": new, "old": old,
                            "scores": values, "estimated_loss_pp": 100 * (values[0] - values[1])})
        plans[law] = sorted(ordered, key=lambda r: (-r["estimated_loss_pp"], r["case"]))[:3]
    paths = (Path(__file__), source, folder / "design.json",
             benchmark.ROOT / "scripts/stage26/verify_fcid_enclosures.py")
    design = {"plans": plans, "cells": [256, 512, 1024],
              "selection": "Three largest estimated losses of uniform choice per tilted law",
              "hashes": {p.resolve().relative_to(benchmark.ROOT).as_posix():
                         benchmark.common.sha256_file(p) for p in paths}}
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        benchmark.common.dump(receipt, design)
        return
    if json.loads(receipt.read_bytes()) != design:
        raise ValueError("Weighted audit selection changed")
    start = perf_counter()
    results = []
    for law, entries in plans.items():
        for entry in entries:
            state = states[tuple(entry["case"])]
            actions = benchmark.common.ordered_actions(state)
            atoms = benchmark.common.share_law(state, .5)
            lower, upper = -1., 1.
            history = []
            for size in design["cells"]:
                audit = WeightedCellAudit(state, actions, atoms, size, LAWS[law])
                bounds = [audit.score(actions[i] if i is not None else None)
                          for i in (entry["new"], entry["old"])]
                for score, (lo, hi) in zip(entry["scores"], bounds, strict=True):
                    if not lo - 2e-9 <= score <= hi + 2e-9:
                        raise AssertionError((entry["case"], law, score, lo, hi))
                lower = max(lower, bounds[0][0] - bounds[1][1])
                upper = min(upper, bounds[0][1] - bounds[1][0])
                history.append({"cells": size, "loss_pp": [100 * lower, 100 * upper]})
                if lower > 1e-8 or upper < -1e-8:
                    break
            results.append(entry | {"law": law, "history": history,
                                    "status": ("confirmed" if lower > 1e-8 else
                                               "contradicted" if upper < -1e-8 else "unresolved")})
    benchmark.common.dump(args.output / "result.json", {"results": results,
                                                        "runtime_seconds": perf_counter() - start})
    print([(r["law"], r["status"], r["history"][-1]["loss_pp"]) for r in results])


if __name__ == "__main__":
    main()
