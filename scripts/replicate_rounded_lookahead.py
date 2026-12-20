"""Run the fixed lookahead comparison on the remaining development recipes."""

from argparse import ArgumentParser
import json
from pathlib import Path

import rounded_rank_lookahead as lookahead
from audit_fcid_two_query import dump
from food_carbon_cert.data import sha256_file


PARENT = lookahead.ROOT / "results/current/rounded-rank-lookahead"
CHALLENGER = "uniform_lookahead"
COMPARATOR = "uniform_greedy"
WORLDS = tuple(range(29310, 29322))


def protocol():
    _, first, reserve, _ = lookahead.receipt()
    _, _, all_development, _ = lookahead.pilot.full.register()
    cases = all_development[len(first):]
    pair_ids = lookahead.pilot.full.pilot.pair_ids

    def ids(part):
        return {code for pair in pair_ids(part) for code in pair}

    if len(cases) != 60 or len(ids(cases)) != 120:
        raise AssertionError("expected 60 recipe-disjoint replication pairs")
    if ids(cases) & (ids(first) | ids(reserve)):
        raise AssertionError("development replication overlaps with another cohort")
    read = lookahead.pilot.full.pilot.read
    parent = read(PARENT / "design.json")
    if (parent["code_sha256"] != sha256_file(Path(lookahead.__file__)) or
            parent["development_pairs"] != pair_ids(first)):
        raise ValueError("parent code or development set changed")
    summary = read(PARENT / "development.json")
    if summary["challenger"] != CHALLENGER or summary["baseline"] != COMPARATOR:
        raise ValueError("fixed policy identities disagree with the parent")
    registry = {
        "replication_script_sha256": sha256_file(Path(__file__)),
        "parent_design_sha256": sha256_file(PARENT / "design.json"),
        "parent_summary_sha256": sha256_file(PARENT / "development.json"),
        "model_sha256": parent["model_sha256"],
        "scope": "remaining previously studied FCID development pairs, disjoint from rounded-lookahead pilot",
        "pair_ids": pair_ids(cases), "factor_seeds": WORLDS, "reserve_pairs_evaluated": 0,
        "challenger": CHALLENGER, "comparator": COMPARATOR,
        "endpoints": ["terminal certification coverage", "mean acquisitions under a two-query budget"],
        "primary_contrast": "fixed uniform lookahead minus fixed uniform greedy",
        "paired_bootstrap": parent["inference"],
        "other_policies": "matched exploratory learned policies and hindsight capacity bound",
    }
    return registry, cases


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "run"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    design, cohort = protocol()
    receipt = args.output / "design.json"
    if args.mode == "register":
        args.output.mkdir(parents=True)
        dump(receipt, design)
        print(f"Registered {len(cohort)} development replication pairs", flush=True)
    else:
        with receipt.open(encoding="utf-8") as stream:
            if json.load(stream) != json.loads(json.dumps(design)):
                raise ValueError("replication design, inputs or code changed")
        lookahead.evaluate(args.output, "replication", cohort, WORLDS, None,
                           {"challenger": CHALLENGER, "comparator": COMPARATOR})
