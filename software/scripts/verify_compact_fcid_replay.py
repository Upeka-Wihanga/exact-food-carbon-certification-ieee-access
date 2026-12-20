"""Compare a locally regenerated FCID confirmation with the frozen evidence."""

import argparse
import json
from pathlib import Path


def verify(frozen: Path, replay: Path) -> dict:
    allowed_changes = {
        "design.json": {"input_sha256"},
        "development.json": set(),
        "holdout_outcomes.json": set(),
        "summary.json": {"design_sha256", "runtime_seconds"},
    }
    for name, expected in allowed_changes.items():
        old = json.loads((frozen / name).read_text(encoding="utf-8"))
        new = json.loads((replay / name).read_text(encoding="utf-8"))
        if expected:
            if old.keys() != new.keys():
                raise ValueError(f"{name}: fields changed")
            changed = {key for key in old if old[key] != new[key]}
            if changed != expected:
                raise ValueError(f"{name}: unexpected changes {changed}")
        elif old != new:
            raise ValueError(f"{name}: replay differs from frozen evidence")
    design = json.loads((replay / "design.json").read_text(encoding="utf-8"))
    summary = json.loads((replay / "summary.json").read_text(encoding="utf-8"))
    return {
        "scope": "local FCID confirmation using compact inputs",
        "artifact_differences": {name: sorted(keys) for name, keys in allowed_changes.items()},
        "input_sha256": design["input_sha256"],
        "design_sha256": summary["design_sha256"],
        "development_pairs": len(design["development_ids"]),
        "holdout_pairs": len(design["heldout_ids"]),
        "coverage": summary["coverage"],
        "champion": summary["champion"],
        "difference_pp": summary["difference_pp"],
        "paired_95_ci_pp": summary["paired_95_ci_pp"],
        "safety": summary["safety"],
        "runtime_seconds": summary["runtime_seconds"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frozen", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    receipt = verify(args.frozen, args.replay)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
