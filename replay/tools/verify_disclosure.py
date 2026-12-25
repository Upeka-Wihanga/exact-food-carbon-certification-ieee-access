"""Audit recipe reuse and optionally replay the archived development checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys


def read(path):
    return json.loads(path.read_bytes())


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--development", type=Path, help="Fresh output directory for checkpoint replay")
    args = parser.parse_args()
    root = args.root.resolve()
    results = root / "results/current"
    primary = results / "coverage-followup/fcid-confirmation/design.json"
    pilot = results / "learned-disclosure/design.json"
    model = results / "full-share-disclosure-verified"
    design = read(model / "design.json")
    history = read(pilot)
    verify(primary, history["input_sha256"][primary.relative_to(root).as_posix()])
    verify(pilot, design["prior_design_sha256"])
    verify(root / "scripts/learn_full_share.py", design["code_sha256"])
    for name, digest in history["code_sha256"].items():
        verify(root / name, digest)
    training = read(model / "training.json")
    verify(model / "design.json", training["design_sha256"])
    verify(model / "training.json", read(model / "development.json")["trained_sha256"])
    for candidate in training["candidates"].values():
        if "file" in candidate:
            verify(model / candidate["file"], candidate["sha256"])

    def members(pairs):
        return {code for pair in pairs for code in pair}

    split = read(primary)
    holdout = members(split["heldout_ids"])
    cohorts = {
        "FCID development": members(split["development_ids"]),
        "Screening": members(read(results / "screened-policy-benchmark/design.json")["pair_ids"]),
        "ML training": set(design["training_ids"]),
        "ML validation": set(design["validation_ids"]),
        "ML development": members(design["development_pairs"]),
        "ML reserve": members(design["reserve_pairs"]),
    }
    for label, ids in cohorts.items():
        print(label, len(ids), "shared with primary holdout", len(ids & holdout))
    groups = [ids for label, ids in cohorts.items() if label.startswith("ML")]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("Exploratory split overlap")
    if not args.development:
        return

    from importlib.metadata import version
    if "CatBoost " + version("catboost") != history["gpu_library"]:
        raise ValueError("Use the CatBoost version in the pilot design")
    index = root / "compact-inputs/fcid-pair-index.csv"
    factors = root / "compact-inputs/factors.csv"
    verify(index, "d35ee9992c8ef71f6936bf4d5ea08fe905ad63efca4030683df4243cc7c8fb27")
    for name, digest in history["input_sha256"].items():
        if name.endswith("Stage18_1_FCID_Action_Results.csv"):
            continue  # The regenerated three-column index has its own digest above.
        verify(factors if name.endswith("Factor_Variability_Audit.csv") else root / name, digest)
    sys.path[:0] = [str(root / folder) for folder in ("src", "scripts", "scripts/stage26")]
    import learn_full_share as regression
    import matched_scoring_benchmark as benchmark

    benchmark.INPUTS = (benchmark.INPUTS[0], index, factors)
    population, _ = benchmark.fcid_states(10000)
    lookup = {
        tuple(ids): case for ids, case in zip(regression.pilot.pair_ids(population), population, strict=True)
    }
    cases = [lookup[tuple(ids)] for ids in design["development_pairs"]]
    out = args.development.resolve()
    out.mkdir()
    for name in ["design.json", "training.json", *[p.name for p in model.glob("*.cbm")]]:
        shutil.copyfile(model / name, out / name)
    regression.evaluate(out, cases, "development")
    actual = read(out / "development.json")
    expected = read(model / "development.json")
    for regime, values in expected["results"].items():
        for key in ("coverage_and_queries", "first_choices_changed", "paired_policy_comparisons"):
            if actual["results"][regime][key] != values[key]:
                raise ValueError(f"Mismatch in {regime} {key}")
    if actual["reserve_release_criteria"] != expected["reserve_release_criteria"]:
        raise ValueError("Reserve decision differs")
    print("Archived development policy results reproduced.")


if __name__ == "__main__":
    main()
