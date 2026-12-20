"""Bound the value of a contingent second query on the existing scoring law."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from audit_fcid_two_query import ROOT, dump, eligible_states, share_atoms
from fcid_coverage_confirmation import static_value
from food_carbon_cert.data import sha256_file
from food_carbon_cert.disclosure import ShareInterval
from food_carbon_cert.stage26 import ActionKind, FoodSide, Stage26FoodState, Stage26PairState, state_value
from food_carbon_cert.uncertainty import FactorInterval
from matched_scoring_benchmark import load_cases, ordered_actions, share_law
from two_query_reference import Reference, integrate_max

STRIPS = 16
TOLERANCE = 0.001  # Absolute probability, or 0.1 percentage points.
CHECK = 2e-9


def region_strip_mass(region, edges, *, certain):
    """Bound the conditional mass of an affine event throughout each strip."""
    if region.offsets.size == 0:
        return np.ones(len(edges) - 1)
    if region.offsets.size == 1 and not np.any(region.slopes):
        return np.full(len(edges) - 1, float(region.offsets[0] < 0))
    a = region.slopes[:, 0]
    vertices = edges[:, None] * a
    left, right = vertices[:-1], vertices[1:]
    extreme = np.maximum(left, right) if certain else np.minimum(left, right)
    # Pad represented affine constraints for the floating-point extrema arithmetic.
    pad = 16 * np.finfo(float).eps * (1 + np.abs(region.offsets)
                                      + np.abs(region.slopes).sum(axis=1))
    offsets = extreme + region.offsets + (pad if certain else -pad)
    if region.slopes.shape[1] == 1:
        return np.all(offsets < 0, axis=1).astype(float)
    b = region.slopes[:, 1]
    negative, positive = b < 0, b > 0
    impossible = np.any(offsets[:, b == 0] >= 0, axis=1)
    with np.errstate(over="ignore"):
        lower = np.maximum(0, np.max(-offsets[:, negative] / b[negative], axis=1, initial=0))
        upper = np.minimum(1, np.min(-offsets[:, positive] / b[positive], axis=1, initial=1))
    width = np.maximum(0, upper - lower)
    slack = 8 * np.finfo(float).eps
    return np.where(impossible, 0, np.clip(width + (-slack if certain else slack), 0, 1))


def strip_mass(event, edges, certain):
    parts = [region_strip_mass(r, edges, certain=certain) for r in event.directions]
    # The two exact strict-sign regions are disjoint. Upper supersets may overlap.
    return np.minimum(1, parts[0] + parts[1])


class Continuations:
    """Common stop and continuation probabilities for one first action."""

    def __init__(self, reference, first):
        self.reference = reference
        self.first = first
        self.actions = (None, *(a for a in reference.actions if a != first))
        if first.kind is ActionKind.SHARE:
            entries = reference.law(first)
            self.weights = np.array([weight for _, weight in entries])
            self.rows = [self.events(atom) for atom, _ in entries]
        else:
            self.rows = [self.events(None)]

    def events(self, atom):
        first = (self.first, atom)
        out = [((self.reference.event_for(first), 1),)]
        for action in self.actions[1:]:
            law = self.reference.law(action) if action.kind is ActionKind.SHARE else ((None, 1),)
            out.append(tuple((self.reference.event_for(first, (action, value)), weight)
                             for value, weight in law))
        return out

    def probabilities(self, row, prefix, nodes=None):
        values = []
        for entries in row:
            total = 0.
            for event, weight in entries:
                dim = event.directions[0].slopes.shape[1]
                if dim == len(prefix):
                    value = float(event.includes(prefix))
                elif nodes is None:
                    value = event.mass(prefix)
                else:
                    value = sum(event.includes((*prefix, y)) for y in nodes) / len(nodes)
                total += weight * value
            values.append(total)
        return values

    def exact(self):
        if self.first.kind is ActionKind.SHARE:
            return sum(weight * max(self.probabilities(row, ()))
                       for weight, row in zip(self.weights, self.rows, strict=True))
        row = self.rows[0]
        knots = [x for entries in row for event, _ in entries for x in event.breakpoints()]
        return integrate_max(lambda x: self.probabilities(row, (x,)), knots)[0]

    def grid(self, nodes):
        if self.first.kind is ActionKind.SHARE:
            return sum(weight * max(self.probabilities(row, (), nodes))
                       for weight, row in zip(self.weights, self.rows, strict=True))
        return float(np.mean([max(self.probabilities(self.rows[0], (x,), nodes)) for x in nodes]))

    def fixed_values(self):
        ref, first = self.reference, self.first
        if first.kind is ActionKind.SHARE:
            return self.weights @ np.array([self.probabilities(row, ()) for row in self.rows])
        return np.array([ref.event_for((first, None)).mass(),
                         *(static_value(ref, (first, action)) for action in self.actions[1:])])

    def enclosure(self, strips):
        if self.first.kind is ActionKind.SHARE:
            scores = np.asarray([self.probabilities(row, ()) for row in self.rows])
            return scores, scores, self.weights
        edges = np.linspace(0, 1, strips + 1)
        results = [
            np.stack([sum(weight * strip_mass(event, edges, certain)
                          for event, weight in entries) for entries in self.rows[0]], axis=1)
            for certain in [True, False]
        ]
        return *results, np.diff(edges)


def bound(continuations, strips=STRIPS):
    """Enclose adaptive value and the regret of an implementable fixed choice."""
    low, high, weights = continuations.enclosure(strips)
    low = np.maximum(0, low - CHECK / 100)
    high = np.minimum(1, high + CHECK / 100)
    index = int(np.argmax(weights @ low))
    other = np.delete(high, index, axis=1)
    best_other = np.max(other, axis=1, initial=0.)
    regret = float(weights @ np.maximum(0, best_other - low[:, index]))
    upper = float(weights @ high.max(axis=1))
    lower = float(weights @ low[:, index])
    return lower, upper, min(regret, upper - lower), index


def select(reference, strips, tolerance=TOLERANCE):
    """Search only branches that can still improve the guaranteed policy value."""
    candidates = [Continuations(reference, action) for action in reference.actions]
    intervals = [bound(c, strips) for c in candidates]
    best = int(np.argmax([row[0] for row in intervals]))
    value = intervals[best][0]
    choice = best, intervals[best][3]
    integrated = []
    for i in sorted(range(len(intervals)), key=lambda j: -intervals[j][1]):
        if intervals[i][1] <= value + tolerance:
            break
        score = candidates[i].exact()
        integrated.append(i)
        if score > value:
            value = score
            choice = i, None
    return candidates, intervals, choice, integrated


def benchmark(state, actions, atoms, strips, margin=1e-12):
    def factory():
        return Reference(state, actions, atoms, margin=margin)

    # Each path starts with a fresh geometry and event cache.
    start = perf_counter()
    exact_ref = factory()
    exact = [Continuations(exact_ref, a).exact() for a in actions]
    exact_time = perf_counter() - start
    start = perf_counter()
    nodes = (np.arange(17) + .5) / 17
    grid_ref = factory()
    grid = [Continuations(grid_ref, a).grid(nodes) for a in actions]
    grid_time = perf_counter() - start
    start = perf_counter()
    candidates, intervals, (chosen, fixed), integrated = select(factory(), strips)
    hybrid_time = perf_counter() - start
    fixed_scores = [c.fixed_values() for c in candidates]
    for i, ((low, high, regret, plan), values) in enumerate(zip(intervals, fixed_scores, strict=True)):
        if not low - CHECK <= values[plan] <= exact[i] + CHECK or exact[i] > high + CHECK:
            raise AssertionError((i, low, high, exact[i], values.tolist()))
        if not -CHECK <= exact[i] - values[plan] <= regret + CHECK:
            raise AssertionError((i, regret, exact[i], values.tolist()))
    achieved = exact[chosen] if fixed is None else fixed_scores[chosen][fixed]
    loss = max(0., max(exact) - achieved)
    if loss > TOLERANCE + CHECK:
        raise AssertionError(("policy lost more than tolerance", loss))
    return {
        "actions": [a.action_id for a in actions],
        "exact": exact, "grid_17": grid, "intervals": intervals,
        "fixed_values": [v.tolist() for v in fixed_scores],
        "exact_integrations": len(integrated), "selected_action": actions[chosen].action_id,
        "selected_continuation": "adaptive" if fixed is None else (
            candidates[chosen].actions[fixed].action_id if fixed else "stop"),
        "policy_loss_pp": 100 * loss,
        "grid_first_action_loss_pp": 100 * max(0., max(exact) - exact[int(np.argmax(grid))]),
        "seconds": {"exact": exact_time, "grid17": grid_time, "screened": hybrid_time},
    }


def fixture(strips):
    state = Stage26PairState(
        Stage26FoodState("A", ("X", "Y"), 1, ShareInterval(.5, 1)),
        Stage26FoodState("B", ("B",), 1, ShareInterval.point(1)),
        {"X": FactorInterval(2, 4), "Y": FactorInterval(1, 7), "B": FactorInterval(3, 3)},
        frozenset(), 2,
    )
    result = benchmark(state, ordered_actions(state), {FoodSide.A: ((.5, .5), (1., .5))},
                       strips, margin=0)
    if not np.allclose(result["exact"], [5/6, 5/8, 7/12], atol=CHECK, rtol=0):
        raise AssertionError("worked example disagrees with its analytical scores")
    return result


def run(output, strips):
    fixture_scores = fixture(strips)
    matched_scores = ROOT / "results/current/coverage-followup/matched/scores.json"
    registered_scores = ROOT / "results/current/fcid-two-query/scores.json"
    expected = json.loads(matched_scores.read_text(encoding="utf-8"))
    prior = {(r["source"], tuple(r["food_ids"])): r["designs"]["primary"] for r in expected}
    receipt, cases = load_cases(24)
    rows = []
    for source, group, state in cases:
        actions = ordered_actions(state)
        ids = state.food_a.recipe_id, state.food_b.recipe_id
        if state_value(state).certified or not actions:
            continue
        record = benchmark(state, actions, share_law(state, .5), strips)
        original = prior[(source, ids)]["scores"]["17"]
        if record["actions"] != [r["action"] for r in original]:
            raise AssertionError("recorded action IDs differ")
        for key, existing in [("exact", "reference"), ("grid_17", "grid")]:
            if not np.allclose(record[key], [r[existing] for r in original], atol=CHECK, rtol=0):
                raise AssertionError(f"{key} scores differ from the earlier benchmark")
        rows.append({"source": source, "group": group, "food_ids": ids, **record})
    prior_audit = json.loads(registered_scores.read_text(encoding="utf-8"))
    states, _, _ = eligible_states()
    for pair in prior_audit["pairs"]:
        pair_id = pair["pair_id"]
        state, actions = states[pair_id]
        record = benchmark(state, actions, share_atoms(state), strips)
        if record["actions"] != [r["action_id"] for r in pair["scores"]] or not np.allclose(
                record["exact"], [r["reference"] for r in pair["scores"]], atol=CHECK, rtol=0):
            raise AssertionError(f"registered pair {pair_id} differs from the reference")
        rows.append({"source": "FCID registered audit", "pair_id": pair_id, **record})
    counts = {}
    for source in ("Guan61", "FCID", "FCID registered audit", "all"):
        subset = [row for row in rows if source == "all" or row["source"] == source]
        counts[source] = {
            "decision_states": len(subset),
            "first_actions": sum(len(r["actions"]) for r in subset),
            "exact_integrations": sum(r["exact_integrations"] for r in subset),
            "states_skipping_all_integrations": sum(r["exact_integrations"] == 0 for r in subset),
            "fixed_continuation_bound_at_most_tolerance": sum(
                interval[2] <= TOLERANCE for r in subset for interval in r["intervals"]),
            "maximum_policy_loss_pp": max(r["policy_loss_pp"] for r in subset),
            "median_ms": {key: 1000 * median(r["seconds"][key] for r in subset)
                          for key in ("exact", "grid17", "screened")},
            "total_seconds": {key: sum(r["seconds"][key] for r in subset)
                              for key in ("exact", "grid17", "screened")},
        }
    dump(output, {"strips": strips, "policy_tolerance_pp": 100 * TOLERANCE,
                  "summary": counts, "cases": rows, "fixture": fixture_scores,
                  "baseline_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p)
                                      for p in (matched_scores, registered_scores)},
                  "input_sha256": receipt["input_sha256"], "code_sha256": receipt["code_sha256"] |
                  {Path(__file__).name: sha256_file(Path(__file__))}})
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--strips", type=int, default=STRIPS)
    args = parser.parse_args()
    if args.strips < 1:
        parser.error("strips must be positive")
    run(args.output, args.strips)
