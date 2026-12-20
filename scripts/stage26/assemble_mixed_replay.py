"""Create the local independent replay archive after both experiments pass checks."""

from argparse import ArgumentParser
import io
import json
from pathlib import Path
from shutil import move
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from food_carbon_cert.data import sha256_file


ROOT = Path(__file__).resolve().parents[2]
CURRENT = ROOT / "results/current"
FCID = CURRENT / "fcid-two-query"
GUAN = CURRENT / "stage26"
CODE = "46bfd8012cb7f5297a881c96c50f6e2dada0e911"


def report_fcid():
    scores = json.loads((FCID / "scores.json").read_text(encoding="utf-8"))
    independent = json.loads((FCID / "independent_enclosures.json").read_text(encoding="utf-8"))
    refined = json.loads((FCID / "refined_losses.json").read_text(encoding="utf-8"))
    if (independent["source_scores_sha256"] != sha256_file(FCID / "scores.json")
            or refined["scores_sha256"] != sha256_file(FCID / "scores.json")):
        raise ValueError("independent FCID results refer to a different source scoring run")
    counts = {str(pair["pair_id"]): len(pair["scores"]) for pair in scores["pairs"]}
    if len(counts) != 6 or counts != {k: len(v) for k, v in independent["checks"].items()}:
        raise ValueError("incomplete six-state score audit")
    changes = [pair for pair in scores["pairs"] if pair["grid_changes_selected_action"]]
    return {
        "scores_checked": sum(counts.values()),
        "pairs_checked": len(counts),
        "grid_choice_changes": len(changes),
        "independent_lp_sign_checks": sum(p["independent_lp_sign_checks"] for p in scores["pairs"]),
        "shared_corners_enumerated": sum(p["shared_corners_enumerated"] for p in scores["pairs"]),
        "polygon_slice_checks": sum(p["polygon_slice_checks"] for p in scores["pairs"]),
        "refined_first_action_losses": refined["pairs"],
        "runtime_seconds": {"reference": scores["runtime_seconds"],
                            "independent_64_cells": independent["runtime_seconds"],
                            "refined_4096_cells": refined["runtime_seconds"]},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    fcid = report_fcid()
    guan = json.loads((GUAN / "summary.json").read_text(encoding="utf-8"))
    replay = json.loads((GUAN / "reproducibility.json").read_text(encoding="utf-8"))
    if guan["g26_0"]["verdict"] != "PASS" or not replay["all_match"]:
        raise ValueError("Guan61 safety or deterministic replay gate did not pass")
    if guan["total_evaluated_trajectories"] != 222 * 4 * 100 * 7:
        raise ValueError("incomplete held-out benchmark")
    receipt = json.loads((GUAN / "run_manifest.json").read_text(encoding="utf-8"))
    for name, digest in receipt["file_sha256"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"benchmark code changed at {name}")
    tracked_code = subprocess.check_output(["git", "archive", "--format=zip", CODE], cwd=ROOT)
    paths = {
        "README.md": ROOT / "docs/research/mixed-acquisition-replay.md",
        "mixed-acquisition-replay.md": ROOT / "docs/research/mixed-acquisition-replay.md",
        "results.md": ROOT / "docs/research/mixed-acquisition-results.md",
        "fcid-two-query-results.md": ROOT / "docs/research/fcid-two-query-results.md",
        "stage26/readiness-rehearsal.json": ROOT / ".cache/targeted-rehearsal-fast.log",
        "stage26/prior-input-checks.json": ROOT / ".cache/targeted-prior-input-check.json",
        "stage26/independent-claim-checks.json": ROOT / ".cache/targeted-benchmark-claims.json",
        "stage26/targeted-regression-tests.txt": ROOT / ".cache/targeted-compat-tests-fixed.log",
        "code/scripts/stage26/verify_prior_inputs.py": (
            ROOT / "scripts/stage26/verify_prior_inputs.py"
        ),
        "code/scripts/stage26/verify_benchmark_claims.py": (
            ROOT / "scripts/stage26/verify_benchmark_claims.py"
        ),
    }
    paths.update({f"fcid-two-query/{p.name}": p for p in FCID.glob("*.json")})
    for name in ("run_manifest.json", "summary.json", "reproducibility.json",
                 "bootstrap_primary.csv.gz"):
        paths[f"stage26/{name}"] = GUAN / name
    for run in ("pass1", "pass2"):
        paths.update({f"stage26/{run}/{p.name}": p for p in (GUAN / run).iterdir()
                      if p.is_file()})
    registered_inputs = json.loads((FCID / "registration.json").read_text(encoding="utf-8"))
    for name, digest in registered_inputs["inputs_sha256"].items():
        path = ROOT / name
        if sha256_file(path) != digest:
            raise ValueError(f"registered FCID input changed at {name}")
        if not name.startswith("data/raw/"):
            paths[f"code/{name}"] = path
    summary = {"git_commit": CODE, "fcid": fcid, "guan61_primary": guan["primary"],
               "guan61_ci_95": guan["bootstrap"]["ci_95"],
               "stage26_gates": [guan["g26_0"]["verdict"], guan["g26_1_verdict"],
                                 guan["g26_2"]["verdict"]],
               "raw_inputs": "FCID source CSV and Guan workbook obtained separately",
               "files": {name: sha256_file(path) for name, path in sorted(paths.items())}}
    if args.archive.exists():
        raise FileExistsError(args.archive)
    with TemporaryDirectory(dir=args.archive.parent) as temp:
        staged = Path(temp) / "replay.zip"
        with ZipFile(staged, "x", compression=ZIP_DEFLATED, compresslevel=6) as output:
            for name, path in paths.items():
                output.write(path, name)
            verified_source = receipt["file_sha256"] | registered_inputs["code_sha256"]
            with ZipFile(io.BytesIO(tracked_code)) as archive:
                for name in archive.namelist():
                    target = f"code/{name}"
                    if name.endswith("/") or target in paths:
                        continue
                    if name in verified_source:
                        path = ROOT / name
                        if sha256_file(path) != verified_source[name]:
                            raise ValueError(f"verified code changed at {name}")
                        output.write(path, target)
                    else:
                        output.writestr(target, archive.read(name))
            output.writestr("manifest.json", json.dumps(summary, indent=2) + "\n")
        with ZipFile(staged) as result:
            if result.testzip() is not None:
                raise ValueError("replay archive ZIP checksum failed")
        if args.archive.exists():
            raise FileExistsError(args.archive)
        move(staged, args.archive)
    print(json.dumps({"archive": str(args.archive), "sha256": sha256_file(args.archive),
                      **summary["guan61_primary"]}, indent=2))


if __name__ == "__main__":
    main()
