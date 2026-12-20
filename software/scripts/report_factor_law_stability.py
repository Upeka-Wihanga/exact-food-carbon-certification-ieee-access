"""Count first-action choices certified stable under simultaneous factor-law changes."""

from argparse import ArgumentParser
from itertools import chain
import json
from pathlib import Path


RADII = (0., .0001, .001, .005, .01, .025, .05, .10, .25)


def bounds(actions, radius):
    factors = sum(action.startswith("factor:") for action in actions)
    if not factors:
        return [0.] * len(actions)
    factor_first = radius if factors == 1 else radius * (2 - radius)
    return [factor_first if action.startswith("factor:") else radius for action in actions]


def stable(scores, selected, action_bounds):
    if selected is None:
        return False
    candidates = list(zip(
        chain(scores, [0.]), chain(action_bounds, [0.]), strict=True
    ))
    return all(i == selected or scores[selected] - score >
               action_bounds[selected] + bound + 2e-9
               for i, (score, bound) in enumerate(candidates))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = json.loads(args.scores.read_bytes())
    summary = {}
    for cohort, states in source["records"].items():
        counts = []
        for radius in RADII:
            checked = [(
                row["laws"]["uniform"]["envelope"], bounds(row["actions"], radius)
            ) for row in states]
            counts.append(sum(stable(result["scores"], result["selected"], cap)
                              for result, cap in checked))
        if any(left < right for left, right in zip(counts, counts[1:])):
            raise ValueError("Certified counts must be monotone")
        summary[cohort] = {"decision_states": len(states), "certified": counts}
    report = {"radius_total_variation": RADII, "scope": "Post-run margins of the frozen uniform scoring arm",
              "summary": summary}
    encoded = json.dumps(report, indent=2) + "\n"
    args.output.write_text(encoded, encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
