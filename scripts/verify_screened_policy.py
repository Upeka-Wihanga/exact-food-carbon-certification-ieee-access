"""Verify the fresh policy benchmark and its replay from saved trajectories."""

from argparse import ArgumentParser
from pathlib import Path
import gzip
import hashlib
import json
from itertools import chain

import numpy as np


parser = ArgumentParser(description=__doc__)
parser.add_argument("primary", type=Path)
parser.add_argument("replay", type=Path)
parser.add_argument("--output", type=Path)
args = parser.parse_args()
root = Path("results/current")
primary = args.primary
replay = args.replay
protocol = json.loads((primary / "design.json").read_text(encoding="utf-8"))
summary = json.loads((primary / "summary.json").read_text(encoding="utf-8"))
assert (primary / "design.json").read_bytes() == (replay / "design.json").read_bytes()
assert hashlib.sha256((primary / "design.json").read_bytes()).hexdigest() == summary["design_sha256"]
for group in ("input_sha256", "code_sha256"):
    for name, digest in protocol[group].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest


def load(directory):
    with gzip.open(directory / "outcomes.json.gz", "rt", encoding="utf-8") as handle:
        return json.load(handle)


first, second = load(primary), load(replay)
for rows in first, second:
    assert [row["pair"] for row in rows] == protocol["pair_ids"]
    assert [row["category"] for row in rows] == protocol["groups"]
    assert len(set(chain.from_iterable(row["pair"] for row in rows))) == len(rows) * 2
    assert all(0 <= (row["screened_scoring_loss_pp"] or 0) <= 0.1000002 for row in rows)
    for row in rows:
        for name in protocol["methods"]:
            run = row["runs"][name]
            assert 0 <= run["setup_seconds"] <= run["elapsed_seconds"]
            assert len(run["records"]) == len(protocol["worlds"])
            for certified, queries in run["records"]:
                assert certified in (0, 1) and 0 <= queries <= 2
                if row["initial_certified"]:
                    assert certified == 1 and queries == 0
            del run["setup_seconds"], run["elapsed_seconds"]
assert first == second

previous = json.loads((root / "coverage-followup/fcid-confirmation/design.json").read_text())
matched = json.loads((root / "coverage-followup/matched/design.json").read_text())
development = json.loads((root / "coverage-followup/fcid-confirmation/development.json").read_text())
assert development["champion"] == "B4"
old_ids = set(chain.from_iterable(previous["development_ids"] + previous["heldout_ids"]
                                  + [r["food_ids"] for r in matched["cases"] if r["source"] == "FCID"]))
assert old_ids.isdisjoint(set(chain.from_iterable(protocol["pair_ids"])))

replay_summary = json.loads((replay / "summary.json").read_text(encoding="utf-8"))
data = {m: np.asarray([row["runs"][m]["records"] for row in first]) for m in protocol["methods"]}
scores = {}
versus = {}
for method, values in data.items():
    scores[method] = {
        "certified": int(values[:, :, 0].sum()),
        "queries": int(values[:, :, 1].sum()),
        "primary_seconds": summary["scores"][method]["total_seconds"],
        "replay_seconds": replay_summary["scores"][method]["total_seconds"],
    }
    assert np.isclose(summary["scores"][method]["coverage_pct"], 100 * values[:, :, 0].mean())
    assert np.isclose(summary["scores"][method]["mean_queries"], values[:, :, 1].mean())
    if method != "screened":
        delta = data["screened"] - values
        versus[method] = {
            "screened_only_certified": int(np.count_nonzero(delta[:, :, 0] > 0)),
            "comparator_only_certified": int(np.count_nonzero(delta[:, :, 0] < 0)),
            "screened_used_fewer_queries": int(np.count_nonzero(delta[:, :, 1] < 0)),
            "screened_used_more_queries": int(np.count_nonzero(delta[:, :, 1] > 0)),
        }
        for key in ("delta_coverage_pp", "coverage_paired_95_ci_pp", "delta_queries", "queries_paired_95_ci"):
            assert summary["screened_minus_comparators"][method][key] == replay_summary["screened_minus_comparators"][method][key]

result = {"design_sha256": summary["design_sha256"],
          "substantive_replay_match": True, "trials_per_policy": len(first) * len(protocol["worlds"]),
          "counts": scores, "paired_discordance": versus,
          "outcomes_sha256": {p.name: hashlib.sha256((p / "outcomes.json.gz").read_bytes()).hexdigest()
                              for p in (primary, replay)}}
target = args.output or replay / "verification.json"
with target.open("x", encoding="utf-8", newline="\n") as handle:
    json.dump(result, handle, indent=2, sort_keys=True)
    handle.write("\n")
print(json.dumps(result, indent=2))
