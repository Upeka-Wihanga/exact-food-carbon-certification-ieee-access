"""Recompute reported benchmark claims from arrays and count receipts."""

from argparse import ArgumentParser
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def verify(run):
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    with np.load(run / "primary_arrays.npz", allow_pickle=False) as values:
        baseline = values["baseline"]
        oasa = values["oasa"]
        champion = values["champion"]
        cuisine = values["pair_cuisines"]
        seeds = values["seeds"]
    if baseline.shape != (5, 222, 4, 100) or oasa.shape != (222, 4, 100):
        raise ValueError("incomplete Stage 26 arrays")
    if not np.array_equal(seeds, np.arange(26000, 26100)):
        raise ValueError("world identities differ from the frozen seeds")
    names = sorted(set(cuisine))
    by_policy = np.array([baseline[:, cuisine == name].mean(axis=(1, 2, 3))
                          for name in names])
    declared = {fold["held_out_cuisine"]: fold["champion"]
                for fold in summary["fold_champions"]}
    for i, name in enumerate(names):
        training = np.delete(by_policy, i, axis=0).mean(axis=0)
        best = int(np.flatnonzero(training >= training.max() - 1e-12)[0])
        if (declared[name] != f"B{best}"
                or not np.array_equal(champion[cuisine == name], baseline[best, cuisine == name])):
            raise ValueError(f"training-only comparator mismatch for {name}")
    observed = [np.mean([scores[cuisine == name].mean() for name in names])
                for scores in (oasa, champion)]
    actual_delta = float(observed[0] - observed[1])
    if not np.isclose(actual_delta, summary["primary"]["delta"], atol=1e-12, rtol=0):
        raise ValueError("reported coverage difference differs from recomputation")
    with gzip.open(run / "bootstrap_primary.csv.gz", "rt", encoding="utf-8", newline="") as f:
        bootstrap = [float(row["delta"]) for row in csv.DictReader(f)]
    ci = np.quantile(bootstrap, [.025, .975]).tolist()
    if len(bootstrap) != 5000 or not np.allclose(ci, summary["bootstrap"]["ci_95"]):
        raise ValueError("reported interval differs from the replicate file")
    with (run / "first_action_rates.csv").open(encoding="utf-8", newline="") as f:
        action_rows = [row for row in csv.DictReader(f) if row["policy_id"] == "P"]
    coarse = ("ORDER_ONLY", "PLUS_MINUS_5PP")
    tight = ("PLUS_MINUS_1PP",)

    def rate(regimes, group=None):
        rows = [row for row in action_rows if row["regime"] in regimes
                and group in (None, row["held_out_cuisine"])]
        numerator = sum(int(row["factor_first"]) for row in rows)
        denominator = sum(int(row["acquisition_denominator"]) for row in rows)
        return None if not denominator else numerator / denominator

    coarse_rate, tight_rate = rate(coarse), rate(tight)
    directional_count = sum(x is not None and y is not None and y > x for x, y in
                            ((rate(coarse, k), rate(tight, k)) for k in names))
    strong = actual_delta >= .05 and ci[0] > 0
    switching = (coarse_rate is not None and tight_rate is not None and
                 coarse_rate < .5 < tight_rate and tight_rate - coarse_rate >= .2
                 and directional_count >= 6)
    if strong != (summary["g26_1_verdict"] == "STRONG PASS"):
        raise ValueError("policy-value gate mismatch")
    if switching != (summary["g26_2"]["verdict"] == "PASS"):
        raise ValueError("switching gate mismatch")
    return {"verified_training_champions": declared, "delta": actual_delta, "ci_95": ci,
            "coverage_gate": strong, "coarse_factor_first_rate": coarse_rate,
            "tight_factor_first_rate": tight_rate, "directional_cuisines": directional_count,
            "switching_gate": switching}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory), indent=2, sort_keys=True))
