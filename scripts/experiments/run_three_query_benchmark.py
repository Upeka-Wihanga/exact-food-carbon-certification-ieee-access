"""Run the registered three-query scorer and nested two-query reference."""

from argparse import ArgumentParser
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "scripts/stage26")]

from adaptivity_bound import Continuations
from audit_fcid_two_query import ordered_actions
from food_carbon_cert.disclosure import ShareInterval
from food_carbon_cert.stage26 import (
    ActionKind, FoodSide, Stage26FoodState, Stage26PairState, apply_observation
)
from food_carbon_cert.uncertainty import FactorInterval
from matched_scoring_benchmark import share_law
from scipy.integrate import quad
from three_query_envelope import ThreeQueryScorer
from two_query_reference import Reference


def read(path):
    return json.loads(path.read_bytes())


def state_from_record(record):
    def food(sub):
        return Stage26FoodState(sub["recipe_id"], sub["factor_keys"], sub["selected_rank"],
                                ShareInterval(*sub["share_bounds"]), share_observed=sub["share_observed"])
    return Stage26PairState(food(record["food_a"]), food(record["food_b"]),
                            {key: FactorInterval(*pair) for key, pair in record["factor_intervals"].items()},
                            frozenset(record["observed_factor_keys"]), record["budget"], record["spent"])


def nested_reference(record, action_id):
    state = state_from_record(record)
    margin = float(record.get("margin", 1e-12))
    first = next(action for action in ordered_actions(state) if action.action_id == action_id)
    atoms = share_law(state, 0.5)
    if "atoms" in record:
        atoms = {FoodSide(side): [tuple(pair) for pair in choices] for side, choices in record["atoms"].items()}
    geometry = {}

    @cache
    def conditional(observation):
        updated = apply_observation(state, first.acquisition, observation)
        actions = ordered_actions(updated)
        reference = Reference(updated, actions, atoms, margin=margin)
        if first.kind is ActionKind.FACTOR:
            # A factor reply changes the factor box. A share reply changes
            # the composition vertices and needs its own geometry cache.
            reference._geometry = geometry
        if reference.event(()).includes(()) or not actions:
            return float(reference.event(()).includes(()))
        return max(Continuations(reference, second).exact() for second in actions)

    if first.kind is ActionKind.SHARE:
        result = sum(weight*conditional(atom) for atom, weight in atoms[first.acquisition.side])
        return {"coarse": result, "fine": result, "midpoint": result, "warnings": [], "evaluations": len(atoms[first.acquisition.side])}
    box = state.factor_intervals[first.acquisition.factor_key]

    def integrand(x):
        return conditional(box.lower + (box.upper-box.lower)*x)

    warnings = []

    def integral(parts, limit):
        total = 0
        for i in range(parts):
            output = quad(integrand, i/parts, (i+1)/parts, epsabs=2e-9, epsrel=0, limit=limit, full_output=1)
            total += output[0]
            if len(output) > 3:
                warnings.append({"segments": parts, "segment": i, "message": output[3]})
        return total

    coarse, fine = integral(16, 80), integral(32, 120)
    midpoint = sum(integrand((i+0.5)/9) for i in range(9))/9
    return {"coarse": coarse, "fine": fine, "midpoint": midpoint, "warnings": warnings,
            "evaluations": conditional.cache_info().misses}


def envelope(record, action_id):
    from fractions import Fraction as Q

    atoms = None
    if "atoms" in record:
        atoms = tuple(tuple((Q(str(a)), Q(str(w))) for a, w in record["atoms"].get(side, [])) for side in "AB")
    scorer = ThreeQueryScorer(record, margin=record.get("margin", "1e-12"), atoms=atoms)
    options = {scorer.action_id(action): action for action in scorer.eligible((), (None, None))}
    lo, hi, roots, intervals = scorer.score(options[action_id])
    return {"lower": float(lo), "upper": float(hi), "width": float(hi-lo),
            "root_brackets": roots, "pre_envelope_intervals": intervals}


def worker(registration, pair_id, action, method):
    row = next(row for row in registration["selected"] if "|".join(row["pair"]) == pair_id)
    start = perf_counter()
    scores = (envelope if method == "envelope" else nested_reference)(row["state"], action)
    print(json.dumps(scores | {"compute_seconds": perf_counter()-start}, allow_nan=False))


def run(registration_path, destination, method):
    registration = read(registration_path)
    protocol = ROOT / "docs/research/three-query-benchmark-protocol.md"
    if sha256(protocol.read_bytes()).hexdigest() != registration["protocol_sha256"]:
        raise SystemExit("Protocol hash differs from the frozen registration")
    registration_hash = sha256(registration_path.read_bytes()).hexdigest()
    destination.mkdir(parents=True, exist_ok=True)
    methods = ("envelope", "reference") if method is None else (method,)
    for row in registration["selected"]:
        pair_id = "|".join(row["pair"])
        for i, action in enumerate(row["action_ids"]):
            for arm in methods:
                result = destination / f"{'-'.join(row['pair'])}-{i:02}-{arm}.json"
                if result.exists():
                    old = read(result)
                    if old["registration_sha256"] != registration_hash or old["action"] != action or old["arm"] != arm:
                        raise ValueError(f"Existing receipt does not match {result}")
                    continue
                command = [sys.executable, __file__, str(registration_path), str(destination),
                           "--worker", pair_id, action, arm]
                start = perf_counter()
                try:
                    process = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
                    record = ({"status": "complete", "scores": json.loads(process.stdout)}
                              if process.returncode == 0 else {"status": "error", "stderr": process.stderr})
                except subprocess.TimeoutExpired:
                    record = {"status": "timeout"}
                receipt = {"pair": row["pair"], "action": action, "arm": arm, **record,
                           "wall_seconds": perf_counter()-start, "registration_sha256": registration_hash}
                result.write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf-8", newline="\n")
                print(pair_id, action, arm, record["status"], round(receipt["wall_seconds"], 3), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("registration", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--worker", nargs=3)
    parser.add_argument("--method", choices=("envelope", "reference"))
    args = parser.parse_args()
    if args.worker:
        worker(read(args.registration), *args.worker)
    else:
        run(args.registration.resolve(), args.destination.resolve(), args.method)
