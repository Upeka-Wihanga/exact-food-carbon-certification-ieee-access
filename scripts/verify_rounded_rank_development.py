"""Replay the rounded-query development experiment from saved predictions."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

import rounded_rank_development as pilot
from audit_fcid_two_query import dump
from food_carbon_cert.data import sha256_file
from food_carbon_cert.stage26.preflight import generate_factor_world


def replay(folder, output):
    read = pilot.full.pilot.read
    registration = read(folder / "design.json")
    inputs = read(folder / "inputs.json")
    root = Path(__file__).parent
    for name, checksum in registration["code_sha256"].items():
        if sha256_file(root / name) != checksum:
            raise ValueError(f"experiment code changed: {name}")
    if sha256_file(folder / "ordered_rank_share_model.cbm") != inputs["model_sha256"]:
        raise ValueError("saved GPU model changed")
    _, _, data, _ = pilot.full.register()
    cases = data[:pilot.PAIRS]
    if pilot.full.pilot.pair_ids(cases) != registration["pair_ids"]:
        raise ValueError("registered pair identities changed")
    shares = pilot.full.masses([f for _, _, s in cases for f in (s.food_a, s.food_b)])
    boxes = {key: box for _, _, state in cases for key, box in state.factor_intervals.items()}
    worlds = [generate_factor_world(boxes, seed) for seed in registration["seed_worlds"]]
    tasks = []
    for (_, _, initial), predictions in zip(cases, inputs["predictions"], strict=True):
        a, b = (pilot.full.disclose(f, shares[f.recipe_id], pilot.REGIME)
                for f in (initial.food_a, initial.food_b))
        ranks = [(side, rank) for side, f in enumerate((a, b)) for rank in range(1, len(f.factor_keys) + 1)]
        tasks.append((replace(initial, food_a=a, food_b=b), shares,
                      dict(zip(ranks, predictions, strict=True)),
                      [{key: w[key] for key in initial.factor_intervals} for w in worlds]))
    output.mkdir(parents=True)
    pilot.finish(output, tasks)
    if read(output / "outcomes.json") != read(folder / "outcomes.json"):
        raise AssertionError("replay changed outcome or query choice")
    x, y = read(output / "summary.json"), read(folder / "summary.json")
    x.pop("cpu_seconds")
    y.pop("cpu_seconds")
    if x != y:
        raise AssertionError("replay changed coverage summary")

    # Pair-world comparisons retain the correlation within each FCID category.
    values = np.array([r["results"] for r in read(folder / "outcomes.json")])
    names = sorted({category for _, category, _ in cases})
    groups = [[i for i, (_, key, _) in enumerate(cases) if key == name] for name in names]
    rng = np.random.default_rng(29120)
    group_draws = rng.integers(len(groups), size=(5000, len(groups)))
    world_draws = rng.integers(len(worlds), size=(5000, len(worlds)))
    totals = np.array([len(g) for g in groups])[group_draws].sum(axis=1)

    def interval(other):
        delta = values[:, :, other, 0] - values[:, :, 0, 0]
        groups_sum = np.array([delta[g].sum(axis=0) for g in groups])
        draws = np.take_along_axis(groups_sum[group_draws].sum(axis=1), world_draws, axis=1)
        return np.quantile(100 * draws.mean(axis=1) / totals, [.025, .975]).tolist()

    result = {"matched_all_substantive_results": True, "original_design_sha256": sha256_file(folder / "design.json"),
              "paired_95_ci_pp_learned_minus_uniform": interval(1),
              "paired_95_ci_pp_hindsight_minus_uniform": interval(2),
              "category_groups": len(groups), "bootstrap_replicates": 5000, "bootstrap_seed": 29120}
    dump(folder / "verification.json", result)
    print(result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    replay(arguments.folder, arguments.output)
