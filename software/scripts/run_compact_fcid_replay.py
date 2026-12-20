"""Run a local comparison with alternative input paths and a new receipt."""

from pathlib import Path
import sys

import audit_fcid_two_query
import fcid_coverage_confirmation
import matched_scoring_benchmark


if __name__ == "__main__":
    compact, factors, output = map(Path, sys.argv[1:])
    sources = audit_fcid_two_query.INPUTS[0], compact.resolve(), factors.resolve()
    audit_fcid_two_query.INPUTS = sources
    matched_scoring_benchmark.INPUTS = sources
    fcid_coverage_confirmation.INPUTS = sources
    fcid_coverage_confirmation.run("register", output)
    fcid_coverage_confirmation.run("run", output)
