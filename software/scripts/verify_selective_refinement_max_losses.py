"""Post-run independent stress check of the largest observed grid losses."""

from argparse import ArgumentParser
from pathlib import Path

import benchmark_selective_refinement as experiment
from verify_fcid_enclosures import CellAudit
from verify_selective_refinement import read_states


def verify(folder):
    _, cases = experiment.protocol()
    by_id = {tuple(ids): state for ids, (_, _, state) in
             zip(experiment.bench.pair_ids(cases), cases, strict=True)}
    states = [row for row in read_states(folder)["FCID"] if "results" in row]
    checks = {}
    for method in ("grid9", "grid17"):
        row = max(states, key=lambda case: case["results"][method]["loss_pp"])
        state = by_id[tuple(row["case"])]
        actions = experiment.common.ordered_actions(state)
        atoms = experiment.common.share_law(state, .5)
        audit = CellAudit(state, actions, atoms, 256)
        exact = row["results"]["exact"]
        grid = row["results"][method]
        exact_bounds = audit.score(actions[exact["selected"]])
        grid_bounds = (0., 0.) if grid["selected"] is None else audit.score(actions[grid["selected"]])
        checks[method] = {
            "pair_ids": row["case"], "exact_action": actions[exact["selected"]].action_id,
            "grid_action": None if grid["selected"] is None else actions[grid["selected"]].action_id,
            "direct_scorer_loss_pp": grid["loss_pp"], "exact_action_bounds": exact_bounds,
            "grid_action_bounds": grid_bounds,
            "independent_loss_lower_bound_pp": 100 * max(0., exact_bounds[0] - grid_bounds[1]),
        }
    return {"selection": "post-run largest estimated FCID loss for each fixed grid",
            "cells_per_axis": 256, "checks": checks}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    checks = verify(args.folder)
    experiment.common.dump(args.folder / "post-run-loss-check.json", checks)
    for method, result in checks["checks"].items():
        print(method, result["independent_loss_lower_bound_pp"])
