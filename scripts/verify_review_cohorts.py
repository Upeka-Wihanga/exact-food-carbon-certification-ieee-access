"""Check the matched review's FCID outcomes and Guan61 switching counts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_bytes())


def verify_fcid(folder):
    design = read_json(folder / "design.json")
    development = read_json(folder / "development.json")
    outcomes = read_json(folder / "holdout_outcomes.json")
    summary = read_json(folder / "summary.json")
    recipes = [code for cohort in ("development_ids", "heldout_ids")
               for pair in design[cohort] for code in pair]
    assert len(set(recipes)) == len(recipes) == 384
    assert len(development["paired_outcomes"]) == len(design["development_ids"]) == 48
    assert len(outcomes) == len(design["heldout_ids"]) == 144
    champion = max(
        design["baselines"],
        key=lambda name: np.mean([row[name] for row in development["paired_outcomes"]]),
    )
    assert champion == summary["champion"] == development["champion"] == "B4"
    exact = np.asarray([row["exact_two_query"] for row in outcomes])
    baseline = np.asarray([row[champion] for row in outcomes])
    counts = Counter(zip(exact.flat, baseline.flat, strict=True))
    assert dict(counts) == {(0, 0): 3494, (1, 1): 3391, (0, 1): 13, (1, 0): 14}
    delta = exact - baseline
    categories = np.asarray(design["categories"][48:])
    groups = sorted(set(categories))
    assert len(groups) == 33 and delta.shape == (144, 48)
    masks = [categories == group for group in groups]
    group_totals = np.array([delta[mask].sum(axis=0) for mask in masks])
    group_sizes = np.array([np.count_nonzero(mask) for mask in masks])
    rng = np.random.default_rng(27601)
    resampled_groups = rng.integers(len(groups), size=(5000, len(groups)))
    resampled_worlds = rng.integers(delta.shape[1], size=(5000, delta.shape[1]))
    sampled_totals = group_totals[resampled_groups].sum(axis=1)
    draws = np.take_along_axis(sampled_totals, resampled_worlds, axis=1).mean(axis=1)
    draws /= group_sizes[resampled_groups].sum(axis=1)
    interval = 100 * np.quantile(draws, [.025, .975])
    np.testing.assert_allclose(interval, summary["paired_95_ci_pp"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(100 * delta.mean(), summary["difference_pp"], atol=1e-12, rtol=0)
    return {"champion": champion, "recipes": len(recipes), "categories": len(groups),
            "paired_trials": delta.size, "exact_only": counts[1, 0], "b4_only": counts[0, 1],
            "bootstrap_seed_used": 27601, "inherited_design_field": design["bootstrap_seed"],
            "difference_pp": float(100 * delta.mean()), "95_ci_pp": interval.tolist()}


def verify_guan(folder):
    with (folder / "first_action_rates.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["policy_id"] == "P"]
    counts = {}
    for label, regimes in (("coarse", {"ORDER_ONLY", "PLUS_MINUS_5PP"}),
                           ("tight", {"PLUS_MINUS_1PP"})):
        eligible = [row for row in rows if row["regime"] in regimes]
        assert len({row["held_out_cuisine"] for row in eligible}) == 8
        counts[label] = {key: sum(int(row[key]) for row in eligible)
                         for key in ("factor_first", "acquisition_denominator")}
    assert counts == {"coarse": {"factor_first": 14800, "acquisition_denominator": 37500},
                      "tight": {"factor_first": 14400, "acquisition_denominator": 14500}}
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extraction", type=Path, help="Output of verify_reviewer_replay.py")
    args = parser.parse_args()
    print(json.dumps({
        "fcid": verify_fcid(args.extraction / "fcid-confirmation-check"),
        "guan_switching": verify_guan(args.extraction / "historical-replay/stage26"),
    }, indent=2))
