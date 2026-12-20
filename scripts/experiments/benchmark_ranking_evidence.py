"""Replay the registered FCID development cohort and measure ranking evidence."""

import argparse
from collections import Counter
from fractions import Fraction
from gzip import decompress
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import chain
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns


ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in ("src", "scripts", "scripts/stage26", ".")]

import fcid_coverage_confirmation as confirmation
import matched_scoring_benchmark as matched
from app.ranking_evidence import evidence_state, ranking_evidence, verify_evidence
from app.service import Session
from food_carbon_cert.certification.ranking_proof import MAX_PROOF_NODES, ProofFood, build_proof, check_proof
from food_carbon_cert.stage26 import LatentObservations, certify_stage26_state
from food_carbon_cert.stage26.preflight import generate_factor_world


SEED = 27800
REPEATS = 3
PROTOCOL = ROOT / "docs/research/ranking-proof-integration-protocol.md"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def workload(extraction):
    archive = extraction / "results/current/selective-refinement/states.json.gz"
    historical = extraction / "historical-replay/fcid-two-query/registration.json"
    base = extraction / "results/current/coverage-followup"
    previous_path, matched_path = base / "fcid-confirmation/design.json", base / "matched/design.json"
    previous, matched_design = read(previous_path), read(matched_path)
    data = (extraction / "data/raw/Recipes_WWEIA_FCID_0510.csv", extraction / "compact-inputs/fcid-pair-index.csv",
            extraction / "compact-inputs/factors.csv")
    provider_hashes = ("3689803e5ef099fd4831d1136dabba183bff5454fc998fa7d7b7da61cf766c56",
                       "d35ee9992c8ef71f6936bf4d5ea08fe905ad63efca4030683df4243cc7c8fb27",
                       "07039be9e05fa793f99589910cc3ad2e4258d659be67b7ef2980394b86d2e52b")
    for path, expected in zip(data, provider_hashes, strict=True):
        if digest(path) != expected:
            raise ValueError(f"Prepared provider input differs from the frozen source: {path.name}")
    matched.INPUTS = confirmation.INPUTS = data
    excluded = set(chain.from_iterable(previous["development_ids"] + previous["heldout_ids"] +
                                      [row["food_ids"] for row in matched_design["cases"] if row["source"] == "FCID"]))
    cohort, _ = matched.fcid_states(10_000)
    cases = [(source, group, state) for source, group, state in cohort
             if excluded.isdisjoint((state.food_a.recipe_id, state.food_b.recipe_id))][:240]
    identities = confirmation.pair_ids(cases)
    archived = json.loads(decompress(archive.read_bytes()))["FCID"]
    if len(cases) != 240 or identities != [row["case"] for row in archived]:
        raise ValueError("The development case order does not match the registered cohort")
    return cases, identities, (*data, archive, previous_path, matched_path, historical)


def recipe_input(state, group):
    record = {"factors": {key: [box.lower, box.upper] for key, box in sorted(state.factor_intervals.items())}}
    for name, item in (("food_a", state.food_a), ("food_b", state.food_b)):
        interval = item.share_interval
        record[name] = {"name": item.recipe_id, "category": group, "ingredients": list(item.factor_keys),
                        "selected_rank": item.selected_rank, "share_interval": [float(interval.lower), float(interval.upper)]}
    return record


def run_session(session, world):
    trace = [session.snapshot()]
    while action := session.next_action:
        trace.append(session.observe(action.action_id, world.reveal(action)))
    return trace


def frozen_session(path):
    spec = spec_from_file_location("app._ranking_evidence_frozen_baseline", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Session


def variants(session_type, state, group, source_shares):
    record = recipe_input(state, group)
    first, second = state.food_a, state.food_b
    world = LatentObservations(source_shares[first.recipe_id][first.selected_rank - 1],
                               source_shares[second.recipe_id][second.selected_rank - 1],
                               generate_factor_world(state.factor_intervals, SEED))
    session = Session(record)
    old_trace = run_session(session_type(record), world)
    trace = run_session(session, world)
    if trace != old_trace:
        raise AssertionError(f"Evidence integration changed the original session for {first.recipe_id}, {second.recipe_id}")
    return session, trace[-1]


def measure(index, session, final):
    start = perf_counter_ns()
    payload = session.export_evidence()
    export_times = [perf_counter_ns() - start]
    assert payload["result"] == final
    verification = verify_evidence(payload)
    status = verification["status"]
    if final["decision"] == "ABSTAIN":
        assert status == "not_applicable"
        return {"decision": final["decision"], "proof_status": status, "queries": final["spent"]}
    assert status in {"verified", "unavailable"} and verification["decision"] == final["decision"]

    def numeric():
        return certify_stage26_state(evidence_state(payload))

    def produce():
        return ranking_evidence(evidence_state(payload), session.certificate)

    timings = {"numeric": [], "generate": [], "verify": []}
    methods = (numeric, produce, lambda: verify_evidence(payload))
    names = tuple(timings)
    for repeat in range(REPEATS):
        start = perf_counter_ns()
        duplicate = session.export_evidence()
        export_times.append(perf_counter_ns() - start)
        assert duplicate == payload
        for offset in range(len(methods)):
            j = (index + repeat + offset) % len(methods)
            start = perf_counter_ns()
            output = methods[j]()
            timings[names[j]].append(perf_counter_ns() - start)
            if j == 0:
                assert output == session.certificate
            elif j == 1:
                assert output == payload["ranking_proof"]
            else:
                assert output == verification
    # The first export is retained separately to expose cold work.
    result = {name + "_ns": values for name, values in timings.items() if name != "verify" or status == "verified"}
    result.update(decision=final["decision"], proof_status=status, queries=final["spent"],
                  export_ns=export_times[1:], first_export_ns=export_times[0])
    if status == "verified":
        result.update(proof_bytes=len(json.dumps(payload["ranking_proof"], separators=(",", ":")).encode()),
                      proof_nodes=verification["nodes"], proof_bound=verification["upper_bound_winner_minus_loser"])
    return result


def stress_case(size):
    shared = tuple(f"k{index}" for index in range(size - 1))
    share = Fraction(1, size)
    winner, loser = (ProofFood((*shared, key), size, (share, share)) for key in ("lower", "higher"))
    boxes = {key: (Fraction(0), Fraction(2 * size)) for key in shared}
    boxes |= {key: (Fraction(value), Fraction(value)) for key, value in (("lower", 1), ("higher", 2))}
    started = perf_counter_ns()
    tree = build_proof(winner, loser, boxes, Fraction(0))
    elapsed = perf_counter_ns() - started
    assert tree is None, "The registered stress case should exhaust the bounded producer"
    return {"positions_per_food": size, "nondegenerate_shared_factors": size - 1, "true_gap": str(-share),
            "proof_status": "withheld_at_cap", "cap": MAX_PROOF_NODES, "generate_ns": elapsed}


def pilot_crosscheck(path):
    rows = read(path)["rows"]
    for row in rows:
        first, second = (ProofFood(tuple(keys), rank, tuple(map(Fraction, band)))
                         for keys, rank, band in (row["input"]["A"], row["input"]["B"]))
        boxes = {key: tuple(map(Fraction, pair)) for key, pair in row["input"]["factor_boxes"].items()}
        margin = Fraction(row["margin"])
        returned = []
        for label, (a, b) in (("A<B", (first, second)), ("B<A", (second, first))):
            if tree := build_proof(a, b, boxes, margin):
                check_proof(a, b, boxes, margin, tree)
                returned.append(label)
        assert returned == ([row["direction"]] if row["direction"] is not None else []), row["name"]
    return len(rows)


def distribution(values):
    values = sorted(values)
    return {"n": len(values), "median": median(values), "p95": values[ceil(.95 * len(values)) - 1], "max": values[-1]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider_extraction", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    extraction = args.provider_extraction.resolve()
    args.output.mkdir(parents=True)
    cases, identities, inputs = workload(extraction)
    baseline = extraction / "app/service.py"
    pilot = ROOT / "results/current/ranking-proof-pilot/receipt.json"
    code = (Path(__file__).resolve(), ROOT / "app/service.py", ROOT / "app/ranking_evidence.py",
            ROOT / "src/food_carbon_cert/certification/ranking_proof.py", ROOT / "app/__main__.py", ROOT / "app/desktop.py")
    registration = {"protocol_sha256": digest(PROTOCOL), "world_seed": SEED, "pair_ids": identities,
                    "code_sha256": {path.relative_to(ROOT).as_posix(): digest(path) for path in code},
                    "inputs_sha256": {path.relative_to(extraction).as_posix(): digest(path) for path in (*inputs, baseline)},
                    "pilot_sha256": digest(pilot), "case_repeats": REPEATS}
    write(args.output / "registration.json", registration)
    baseline_session = frozen_session(baseline)
    shares = confirmation.recipe_shares(cases)
    rows = []
    for index, (_, group, state) in enumerate(cases):
        session, final = variants(baseline_session, state, group, shares)
        row = measure(index, session, final)
        rows.append({"pair": identities[index], "group": group, "observations": final["observations"],
                     "normalized_input_sha256": sha256(json.dumps(session.input_record, sort_keys=True).encode()).hexdigest(),
                     **row})
        if (index + 1) % 40 == 0:
            print(f"Checked {index + 1} of {len(cases)} development workflows", flush=True)
    write(args.output / "cases.json", rows)
    certified = [row for row in rows if row["decision"] != "ABSTAIN"]
    proofs = [row for row in certified if row["proof_status"] == "verified"]
    timings = {name: distribution([median(row[name + "_ns"]) / 1e6 for row in certified if name + "_ns" in row])
               for name in ("numeric", "generate", "verify", "export")}
    summary = {"cases": len(rows), "status_counts": dict(Counter(row["proof_status"] for row in rows)),
               "certified": len(certified), "verified": len(proofs), "availability": len(proofs) / len(certified),
               "paired_median_verify_over_numeric": median(median(row["verify_ns"]) / median(row["numeric_ns"]) for row in proofs),
               "proof_bytes": distribution([row["proof_bytes"] for row in proofs]),
               "proof_nodes": distribution([row["proof_nodes"] for row in proofs]), "wall_ms": timings,
               "first_export_wall_ms": distribution([row["first_export_ns"] / 1e6 for row in certified]),
               "pilot_cases_matched": pilot_crosscheck(pilot), "stress": [stress_case(size) for size in (8, 24)],
               "adoption_gate_passed": len(proofs) / len(certified) >= .95 and timings["export"]["p95"] < 100}
    write(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
