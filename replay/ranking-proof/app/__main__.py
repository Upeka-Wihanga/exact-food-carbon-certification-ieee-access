"""Run the desktop demonstration or replay a JSON input without a display."""

from argparse import ArgumentParser
import json
from pathlib import Path

from .service import MODEL_MODES, SAMPLE, SCORERS, read_case, replay


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=SAMPLE)
    parser.add_argument("--prior", choices=MODEL_MODES, default="uniform")
    parser.add_argument("--scorer", choices=SCORERS, default="screened")
    parser.add_argument("--headless", action="store_true")
    evidence = parser.add_mutually_exclusive_group()
    evidence.add_argument("--export-evidence", action="store_true", help="Print the final evidence with any ranking proof")
    evidence.add_argument("--verify-evidence", type=Path, help="Check a saved ranking proof against its declared inputs")
    args = parser.parse_args()
    try:
        if args.verify_evidence:
            from .ranking_evidence import verify_evidence

            result = verify_evidence(read_case(args.verify_evidence))
            print(json.dumps(result, indent=2))
            return 0 if result["status"] == "verified" else 1
        record = read_case(args.input)
        if args.headless or args.export_evidence:
            print(json.dumps(replay(record, args.prior, args.scorer, evidence=args.export_evidence), indent=2))
        else:
            from .desktop import launch

            launch(args.input, record, args.prior, args.scorer)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
