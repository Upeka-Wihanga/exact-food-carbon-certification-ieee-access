"""Score two exact queries using only one- and two-factor histogram marginals."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from benchmark_affine_hull_scoring import factor_score
from benchmark_nonuniform_two_query import WeightedContinuations, benchmark, slab
from food_carbon_cert.stage26 import ActionKind


class SymmetricLawContinuations(WeightedContinuations):
    """Uniform marginals with a shared two-band latent mixture across factors."""

    def __init__(self, reference, first, rho):
        self.rho = rho
        super().__init__(reference, first, ((0., 1., 1.),))

    def factor_integrand(self):
        row = self.rows[0]
        knots = {.5}
        weighted = {}
        for entries in row:
            for event, _ in entries:
                if event.directions[0].slopes.shape[1] == 1:
                    knots.update(event.breakpoints())
                    continue
                parts = tuple(
                    (slab(region, j / 2, (j + 1) / 2), j)
                    for region in event.directions for j in range(2)
                )
                weighted[id(event)] = parts
                for region, _ in parts:
                    knots.update(region.polygon[:, 0])

        def values(x):
            prefix = (x,)
            first_band = int(x >= .5)
            probabilities = []
            for entries in row:
                total = 0.
                for event, weight in entries:
                    if id(event) not in weighted:
                        total += weight * event.includes(prefix)
                        continue
                    for region, second_band in weighted[id(event)]:
                        lo, hi = region.slice(prefix)
                        probability = (1 + self.rho if first_band == second_band
                                       else 1 - self.rho) / 2
                        total += weight * probability * (hi - lo)
                probabilities.append(total)
            return probabilities

        return values, sorted(x for x in knots if 0 < x < 1)


def run(output, design, states):
    rows = []
    for index, (pair, (_, _, state)) in enumerate(zip(design["pair_ids"], states, strict=True)):
        if benchmark.common.state_value(state).certified:
            continue
        actions = benchmark.common.ordered_actions(state)
        if not actions:
            continue
        atoms = benchmark.common.share_law(state, .5)
        reference = benchmark.common.Reference(state, actions, atoms)
        scores = []
        for rho in design["dependence"]:
            values = []
            for action in actions:
                scorer = SymmetricLawContinuations(reference, action, rho)
                if action.kind is ActionKind.SHARE:
                    score = scorer.exact()
                else:
                    score = factor_score(scorer, "hull")
                    np.testing.assert_allclose(score, factor_score(scorer, "quadrature"),
                                               atol=2e-9, rtol=0)
                values.append(float(score))
            scores.append(values)
        uniform = [WeightedContinuations(reference, a, ((0., 1., 1.),)).score("envelope")[0]
                   for a in actions]
        np.testing.assert_allclose(scores[0], uniform, atol=2e-9, rtol=0)
        rows.append({"pair": pair, "actions": [a.action_id for a in actions], "scores": scores,
                     "choices": [benchmark.select_from_scores(vector) for vector in scores]})
        if (index + 1) % 24 == 0:
            print(f"FCID: {index + 1}/{len(states)}", flush=True)
    summary = {}
    for col, rho in enumerate(design["dependence"]):
        losses = []
        for row in rows:
            original, revised = row["choices"][0], row["choices"][col]
            v = row["scores"][col]
            losses.append(100 * ((v[revised] if revised is not None else 0.) -
                                 (v[original] if original is not None else 0.)))
        summary[str(rho)] = {"changes": sum(row["choices"][col] != row["choices"][0] for row in rows),
                             "max_conditional_loss_pp": max(losses), "states": len(rows)}
    benchmark.common.dump(output / "result.json", {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol, states = benchmark.protocol()
    paths = (Path(__file__), Path(__file__).with_name("benchmark_affine_hull_scoring.py"),
             Path(__file__).with_name("benchmark_nonuniform_two_query.py"))
    design = {"pair_ids": protocol["pair_ids"], "dependence": [0., .25, .75],
              "scope": "Previously used FCID cohort, common uniform marginals",
              "hashes": {p.resolve().relative_to(benchmark.ROOT).as_posix():
                         benchmark.common.sha256_file(p) for p in paths}}
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        benchmark.common.dump(receipt, design)
        return
    if json.loads(receipt.read_bytes()) != design:
        raise ValueError("Correlated-law registration changed")
    run(args.output, design, states)


if __name__ == "__main__":
    main()
