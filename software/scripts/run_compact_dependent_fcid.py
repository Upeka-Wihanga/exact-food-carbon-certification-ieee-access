from pathlib import Path
from argparse import ArgumentParser
import json
import sys

import audit_fcid_two_query
import matched_scoring_benchmark

parser = ArgumentParser(description="Replay dependent-factor scoring or enclosures with compact inputs.")
parser.add_argument("compact", type=Path)
parser.add_argument("factors", type=Path)
parser.add_argument("local_design", type=Path)
parser.add_argument("study", choices=("scoring", "audit"))
parser.add_argument("mode", choices=("register", "run"))
parser.add_argument("output", type=Path)
args = parser.parse_args()
compact, factors = args.compact.resolve(), args.factors.resolve()
sources = audit_fcid_two_query.INPUTS[0], compact, factors
audit_fcid_two_query.INPUTS = sources
matched_scoring_benchmark.INPUTS = sources

import audit_correlated_factor_scoring
import benchmark_correlated_factor_scoring

root = audit_fcid_two_query.ROOT
parent = root / "results/current/coverage-followup/fcid-confirmation/design.json"
original = parent.read_bytes()
replacement = args.local_design.read_bytes()
before = json.loads(original)
after = json.loads(replacement)
assert {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)} == {
    "input_sha256"
}
try:
    parent.write_bytes(replacement)
    sys.argv = [sys.argv[0], args.mode, str(args.output)]
    if args.study == "scoring":
        benchmark_correlated_factor_scoring.main()
    else:
        audit_correlated_factor_scoring.main()
finally:
    parent.write_bytes(original)
