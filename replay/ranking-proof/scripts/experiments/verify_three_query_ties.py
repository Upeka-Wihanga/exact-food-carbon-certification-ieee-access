
"""Review-only reproduction of complete three-query envelope vectors."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/stage26"))
from three_query_envelope import ThreeQueryScorer

parser = ArgumentParser(description=__doc__)
parser.add_argument("registration", type=Path)
parser.add_argument("summary", type=Path)
args = parser.parse_args()
registration_path, summary_path = args.registration, args.summary
registration = json.loads(registration_path.read_bytes())
summary = json.loads(summary_path.read_bytes())
results = []
for registered, case in zip(registration["selected"], summary["cases"], strict=True):
    if case["order"] not in ("near_tie", "match"):
        continue
    assert registered["pair"] == case["pair"]
    scorer = ThreeQueryScorer(registered["state"])
    options = {scorer.action_id(action): action for action in scorer.eligible((), (None, None))}
    assert list(options) == registered["action_ids"]
    computed = {key: scorer.score(action) for key, action in options.items()}
    for row in case["actions"]:
        expected = row["envelope"]["scores"]
        lower, upper, roots, intervals = computed[row["action"]]
        assert (float(lower), float(upper), float(upper-lower), roots, intervals) == tuple(
            expected[key] for key in ("lower", "upper", "width", "root_brackets", "pre_envelope_intervals")
        )
    best_lower_bound = max(scores[0] for scores in computed.values())
    winners = [key for key, scores in computed.items() if scores[1] >= best_lower_bound]
    assert winners == case["eligible_choices"]["envelope"]
    assert case["midpoint_canonical_choice"] in winners
    if len(winners) > 1:
        assert all(computed[key][:2] == (best_lower_bound, best_lower_bound) for key in winners)
    others = [scores[1] for key, scores in computed.items() if key not in winners]
    results.append({
        "pair": case["pair"],
        "registered_protocol_order": case["order"],
        "exact_top_status": "unique" if len(winners) == 1 else "multiple_equal_singletons",
        "exact_maximizers": winners,
        "best_lower_bound_minus_highest_excluded_upper_bound": str(best_lower_bound-max(others)) if others else None,
        "midpoint_canonical_choice": case["midpoint_canonical_choice"],
        "matched_archived_float_scores_and_geometry_counts": len(computed),
        "action_bounds": {
            key: {"lower": str(lower), "upper": str(upper), "root_brackets": roots, "curve_intervals": intervals}
            for key, (lower, upper, roots, intervals) in computed.items()
        },
    })
print(json.dumps({
    "registration_sha256": hashlib.sha256(registration_path.read_bytes()).hexdigest(),
    "archived_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
    "scope": "Post-hoc envelope reexecution for only the five complete jointly verified vectors. Nested comparator and wall timing were not reexecuted.",
    "cases": results,
}, indent=2))


