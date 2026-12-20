"""Local research demonstration for the certification engine."""

from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
for name in ("src", "scripts", "scripts/stage26"):
    path = str(ROOT / name)
    if path not in sys.path:
        sys.path.insert(0, path)
