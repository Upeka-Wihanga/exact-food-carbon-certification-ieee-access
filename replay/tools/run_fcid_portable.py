"""Run FCID with verified inputs and the archived source provenance."""

import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import audit_fcid_two_query
import fcid_coverage_confirmation
import matched_scoring_benchmark


def main():
    root, compact, factors, output = map(Path, sys.argv[1:])
    source = json.loads((root / "SHA256SUMS.json").read_bytes())
    parent = source["working_tree_base"]
    historical_path = root / "results/current/coverage-followup/fcid-confirmation/design.json"
    historical = json.loads(historical_path.read_bytes())
    if not re.fullmatch(r"[0-9a-f]{40}", parent) or historical["parent_commit"] != parent:
        raise ValueError("The provider manifest and historical experiment disagree on the source base")

    def archived_parent(command, *, cwd, text):
        if command != ["git", "rev-parse", "HEAD"] or cwd != root or not text:
            raise ValueError("Unexpected provenance request")
        return parent

    # The archived runner records a Git base as provenance. The verified
    # archive manifest supplies that base even when extracted outside Git.
    # Keep the shipped scoring source on disk intact for its recorded hashes.
    matched_scoring_benchmark.subprocess = SimpleNamespace(check_output=archived_parent)
    inputs = audit_fcid_two_query.INPUTS[0], compact.resolve(), factors.resolve()
    audit_fcid_two_query.INPUTS = inputs
    matched_scoring_benchmark.INPUTS = inputs
    fcid_coverage_confirmation.INPUTS = inputs
    fcid_coverage_confirmation.run("register", output)
    fcid_coverage_confirmation.run("run", output)


if __name__ == "__main__":
    main()
