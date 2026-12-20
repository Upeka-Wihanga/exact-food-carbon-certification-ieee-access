"""Run the frozen three-stratum symbolic comparison and write per-action receipts."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from build_adapter import XADD_COMMIT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_matched_symbolic_review import first_choice, reduced_encoding, run_action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prerequisites", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--positive-followup", action="store_true", help="Run registered pair 5 separately")
    args = parser.parse_args()
    prerequisites, build, events, output = (p.resolve() for p in (args.prerequisites, args.build, args.events, args.output))
    registered_pairs, registered_actions = ([5], 13) if args.positive_followup else ([7, 3, 2], 39)
    build_receipt = json.loads((build / "build-receipt.json").read_bytes())
    if build_receipt["fixture_score"] != .75:
        raise ValueError("Required known-answer fixture did not pass")
    event_receipt = json.loads((events / "event-receipt.json").read_bytes())
    event_bytes = (events / "pilot-events.tsv").read_bytes()
    if (event_receipt["pairs"] != registered_pairs or event_receipt["actions"] != registered_actions or
            sha256(event_bytes).hexdigest() != event_receipt["event_sha256"]):
        raise ValueError("Workload does not match the frozen panel receipt")
    expected = json.loads((events / "pilot-reference.json").read_bytes())
    blocks = {part.splitlines()[0].split("\t")[0]: "action\t" + part
              for part in event_bytes.decode("utf-8").split("action\t")[1:]}
    if list(blocks) != list(expected) or len(blocks) != registered_actions:
        raise ValueError("Event order or action count changed")
    java = prerequisites / "jdk-17.0.21.1+2/bin/java.exe"
    includes = os.pathsep.join(map(str, (build / "classes", build / "kclasses",
                                         prerequisites / f"xadd-inference-{XADD_COMMIT}/lib/*",
                                         prerequisites / "kotlinc/lib/*")))
    jvm = [str(java), "-Xmx2048m", "-cp", includes]
    output.mkdir()
    receipt = {"build": build_receipt, "events": event_receipt, "heap_mib": 2048,
               "timeout_seconds": 30, "workers": 1, "actions": {}, "cases": {}}
    for name, content in blocks.items():
        path = output / (name.replace("/", "-").replace(":", "-") + ".tsv")
        started = perf_counter_ns()
        encoding = reduced_encoding(content)
        preprocessing = perf_counter_ns() - started
        path.write_text(encoding, encoding="utf-8", newline="\n")
        _, item = run_action((jvm, path, name, expected[name]), timeout=30)
        item["preprocessing_ns"] = preprocessing
        item["reduced_input_sha256"] = sha256(path.read_bytes()).hexdigest()
        receipt["actions"][name] = item
        (output / "panel-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(name, item["status"], flush=True)
    for pair in event_receipt["pairs"]:
        entries = {name: row for name, row in receipt["actions"].items() if name.startswith(f"{pair}/")}
        counts = dict(Counter(row["status"] for row in entries.values()))
        case = {"counts": counts, "total_actions": len(entries)}
        if all("score" in row and row["score"] is not None and 0 <= row["score"] <= 1 for row in entries.values()):
            exact = {name: row["reference"] for name, row in entries.items()}
            symbolic = {name: row["score"] for name, row in entries.items()}
            first, second = first_choice(exact), first_choice(symbolic)
            ordered = sorted(exact.values(), reverse=True)
            error = max(abs(symbolic[name] - score) for name, score in exact.items())
            case.update(reference_choice=first, symbolic_choice=second, first_choice_agrees=first == second,
                        conditional_loss_pp=100 * (ordered[0] - exact.get(second, 0.0)),
                        max_score_difference=error,
                        choice_sensitive_to_tolerance=(ordered[0] > 0 and
                                                       ordered[0] - ordered[1] <= 2e-10 + 2 * error))
        receipt["cases"][str(pair)] = case
    (output / "panel-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
