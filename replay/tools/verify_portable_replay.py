"""Check Table V evidence from a fresh extraction without an enclosing Git checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("providers", type=Path, help="Directory with the three source-manifest filenames")
    parser.add_argument("output", type=Path, help="New directory for extraction and verification outputs")
    args = parser.parse_args()
    root = args.output.resolve()
    archive = args.archive.resolve()
    providers = args.providers.resolve()
    root.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        archive_manifest = json.loads(bundle.read("SHA256SUMS.json"))
        manifest = archive_manifest["files"]
        if set(bundle.namelist()) != set(manifest) | {"SHA256SUMS.json"}:
            raise ValueError("ZIP entries differ from the manifest")
        for name, expected in manifest.items():
            if not (root / name).resolve().is_relative_to(root) or digest(bundle.read(name)) != expected:
                raise ValueError(f"ZIP payload failed verification: {name}")
        bundle.extractall(root)

    provider_hashes = {}
    source_manifest = json.loads((root / "data/manifests/source_files.json").read_bytes())
    for entry in source_manifest["files"]:
        path = providers / entry["expected_filename"]
        actual = digest(path.read_bytes())
        if actual != entry["sha256"]:
            raise ValueError(f"Provider hash mismatch: {path.name}")
        target = root / entry["local_expected_path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        provider_hashes[path.name] = actual

    scripts = root / "scripts"
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def run(script, *values, code=root):
        pythonpath = (code / "src", code / "scripts/stage26", code / "scripts")
        subprocess.run(
            [sys.executable, str(script), *map(str, values)], cwd=root,
            env=dict(env, PYTHONPATH=os.pathsep.join(map(str, pythonpath))), check=True,
        )

    recipes = root / "data/raw/Recipes_WWEIA_FCID_0510.csv"
    workbook = root / "data/raw/dataFIELDv1.0.xlsx"
    compact = root / "compact-inputs"
    compact.mkdir()
    index, factors = compact / "fcid-pair-index.csv", compact / "factors.csv"
    run(scripts / "regenerate_frozen_fcid_pair_index.py", recipes, workbook, index)
    run(scripts / "regenerate_fcid_factor_table.py", recipes, workbook, index, factors)
    factor_hash = digest(factors.read_bytes())
    if factor_hash != "07039be9e05fa793f99589910cc3ad2e4258d659be67b7ef2980394b86d2e52b":
        raise ValueError("Regenerated factor table differs from the frozen file")

    confirmation = root / "fcid-confirmation-check"
    evidence = root / "results/current"
    run(Path(__file__).with_name("run_fcid_portable.py"), root, index, factors, confirmation)
    run(scripts / "verify_compact_fcid_replay.py",
        evidence / "coverage-followup/fcid-confirmation", confirmation, root / "fcid-receipt.json")
    dependence = {}
    for study in ("scoring", "audit"):
        output = root / f"dependence-{study}-check"
        for mode in ("register", "run"):
            run(scripts / "run_compact_dependent_fcid.py",
                index, factors, confirmation / "design.json", study, mode, output)
        actual = (output / "result.json").read_bytes()
        if actual != (evidence / f"correlated-factor-{study}/result.json").read_bytes():
            raise ValueError(f"Dependence {study} differs from the frozen output")
        dependence[study] = digest(actual)

    nested = root / "historical-replay"
    with zipfile.ZipFile(next((root / "original-archives").glob("*mixed*"))) as bundle:
        bundle.extractall(nested)
    code = nested / "code"
    historical_data = code / "data/raw"
    historical_data.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(recipes, historical_data / recipes.name)
    shutil.copytree(compact, code / "compact-inputs")
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    subprocess.run(
        ["git", "-C", str(code), "-c", "user.name=Replay", "-c", "user.email=replay@example.invalid",
         "commit", "--allow-empty", "-qm", "Local extraction"], check=True,
    )
    six_state = root / "six-state-check"
    run(scripts / "run_compact_historical_fcid.py",
        code / "compact-inputs" / index.name, code / "compact-inputs" / factors.name, six_state, code=code)
    ignored = {
        "registration.json": {"inputs_sha256", "parent_git_commit"},
        "scores.json": {"registration_sha256", "runtime_seconds"},
        "independent_enclosures.json": {"source_scores_sha256", "runtime_seconds"},
        "refined_losses.json": {"scores_sha256", "runtime_seconds"},
    }
    for name, keys in ignored.items():
        expected = json.loads((nested / "fcid-two-query" / name).read_bytes())
        actual = json.loads((six_state / name).read_bytes())
        if {k: v for k, v in actual.items() if k not in keys} != {
            k: v for k, v in expected.items() if k not in keys
        }:
            raise ValueError(f"Six-state audit differs: {name}")

    stage26 = nested / "stage26"
    for name in ("primary_arrays.npz", "first_action_rates.csv"):
        shutil.copyfile(stage26 / "pass1" / name, stage26 / name)
    run(code / "scripts/stage26/verify_benchmark_claims.py", stage26, code=code)
    receipt = {
        "archive_sha256": digest(archive.read_bytes()),
        "archive_payloads_verified": len(manifest),
        "fcid_source_base": archive_manifest["working_tree_base"],
        "fcid_source_base_origin": "Verified provider archive manifest",
        "python": sys.version,
        "provider_hashes": provider_hashes,
        "index_sha256": digest(index.read_bytes()),
        "factors_sha256": factor_hash,
        "fcid_confirmation": json.loads((root / "fcid-receipt.json").read_bytes()),
        "dependence_result_hashes": dependence,
        "six_state_audit": "Substantive fields match all four frozen artifacts",
        "guan_claim_check": "Verified from archived arrays and bootstrap records",
    }
    (root / "reviewer-replay-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
