"""Refine independent certification-probability bounds at grid disagreements."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from audit_fcid_two_query import MARGIN, dump, eligible_states, share_atoms
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26 import ActionKind
from verify_fcid_enclosures import CellAudit


class SliceCellAudit(CellAudit):
    """Count second-reveal cells by integer ranges for each first-reveal cell."""

    def factor_pair_cells(self, *observations):
        key = tuple(action.acquisition.factor_key for action, _ in observations)
        if key in self.events:
            return self.events[key]
        ids = np.array([self.keys.index(name) for name in key])
        u = np.array([j for j in range(len(self.keys)) if j not in ids])
        n = self.size
        x = np.arange(n) / n
        depth = 2e-14
        bounds = [[], []]
        for sign in (1, -1):
            coeff = sign * self.coefficients(None, None)
            displacement = coeff[:, ids] * (self.hi[ids] - self.lo[ids])
            constant = (np.maximum(coeff[:, u], 0) @ self.hi[u]
                        + np.minimum(coeff[:, u], 0) @ self.lo[u]
                        + coeff[:, ids] @ self.lo[ids] + MARGIN)
            for level, certain in enumerate((True, False)):
                a, b = displacement.T
                worst = constant + (np.maximum(a, 0) / n + depth if certain
                                    else np.minimum(a, 0) / n - depth)
                # Ignore a row only when it holds over the entire unit square.
                active = constant + np.maximum(a, 0) + np.maximum(b, 0) >= -depth
                lower = np.full(n, -1.)
                upper = np.full(n, 2.)
                allowed = np.ones(n, dtype=bool)
                for dx, dy, c in zip(a[active], b[active], worst[active], strict=True):
                    intercept = dx * x + c
                    if dy < 0:
                        lower = np.maximum(lower, -intercept / dy)
                    elif dy > 0:
                        upper = np.minimum(upper, -intercept / dy)
                    else:
                        allowed &= intercept < 0
                lower = np.clip(lower, -1., 2.) * n
                upper = np.clip(upper, -1., 2.) * n
                if certain:
                    first = np.floor(lower).astype(int) + 1
                    end = np.ceil(upper).astype(int) - 1
                else:
                    first = np.ceil(lower).astype(int) - 1
                    end = np.floor(upper).astype(int) + 1
                first = np.clip(first, 0, n)
                end = np.where(allowed, np.maximum(first, np.clip(end, 0, n)), first)
                bounds[level].append((first, end))
        probabilities = []
        for (lo_a, hi_a), (lo_b, hi_b) in bounds:
            overlap = np.maximum(0, np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b))
            probabilities.append((hi_a - lo_a + hi_b - lo_b - overlap) / n)
        self.events[key] = tuple(probabilities)
        return self.events[key]

    def score(self, first):
        if first.kind is ActionKind.SHARE:
            return super().score(first)
        initial = (first, None)
        best = tuple(x.astype(float) for x in self.event(initial))
        for second in self.actions:
            if second == first:
                continue
            if second.kind is ActionKind.FACTOR:
                candidate = self.factor_pair_cells(initial, (second, None))
            else:
                candidate = [0., 0.]
                for atom, mass in self.atoms[second.acquisition.side]:
                    for i, mask in enumerate(self.event(initial, (second, atom))):
                        candidate[i] = candidate[i] + mass * mask
            best = tuple(np.maximum(a, b) for a, b in zip(best, candidate))
        return [float(values.mean()) for values in best]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cells", type=int, default=4096)
    args = parser.parse_args()
    started = perf_counter()
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    states, _, _ = eligible_states()
    comparisons = []
    for item in scores["pairs"]:
        if not item["grid_changes_selected_action"]:
            continue
        state, actions = states[item["pair_id"]]
        keys = {a.action_id: a for a in actions}
        audit = SliceCellAudit(state, actions, share_atoms(state), args.cells)
        exact = audit.score(keys[item["exact_first"]])
        chosen = audit.score(keys[item["grid_first"]])
        loss = [max(0., exact[0] - chosen[1]), max(0., exact[1] - chosen[0])]
        if not loss[0] - 2e-10 <= item["first_action_loss"] <= loss[1] + 2e-10:
            raise AssertionError((item["pair_id"], loss, item["first_action_loss"]))
        comparisons.append({"pair_id": item["pair_id"], "reference_choice": exact,
                            "grid_choice": chosen, "loss": loss,
                            "positive_loss_independently_established": loss[0] > 0})
        print(comparisons[-1], flush=True)
    dump(args.out, {"scores_sha256": sha256_file(args.scores), "cells": args.cells,
                    "runtime_seconds": perf_counter() - started, "pairs": comparisons})


if __name__ == "__main__":
    main()
