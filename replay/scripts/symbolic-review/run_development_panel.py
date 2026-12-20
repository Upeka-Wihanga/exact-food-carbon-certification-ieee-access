"""Run the frozen six-case FCID panel with a matched partitioned symbolic encoding."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns

from build_adapter import XADD_COMMIT
from run_partitioned_case import partition, run


SCORE_TOLERANCE = 2e-9
TIE = 1e-12


def choice(scores):
    maximum = max(scores.values())
    if maximum <= TIE:
        return None
    return next(key for key, value in scores.items() if maximum - value <= TIE)


def summarize(cases, rows):
    summary = {}
    for case, metadata in cases.items():
        actions = {name: row for name, row in rows.items() if name.startswith(f"{case}/")}
        fields = {
            "status_counts": dict(Counter(row["status"] for row in actions.values())),
            "action_count": len(metadata["actions"]),
            "factor_actions": metadata["factor_actions"],
            "total_partitions": sum(row["encoded_intervals"] for row in actions.values()),
            "max_action_partitions": max(row["encoded_intervals"] for row in actions.values()),
            "wall_ns": sum(row["wall_ns"] for row in actions.values()),
            "preprocess_ns": sum(row["preprocessing_ns"] for row in actions.values()),
            "kernel_ns_returned_actions": sum(row.get("symbolic_ns", 0) for row in actions.values()),
        }
        if all("score" in row for row in actions.values()):
            expected = {name: row["reference"] for name, row in actions.items()}
            actual = {name: row["score"] for name, row in actions.items()}
            direct, symbolic = choice(expected), choice(actual)
            archived = metadata["archived_selected"]
            archived_name = f"{case}/{metadata['actions'][archived]}" if archived is not None else None
            if direct != archived_name:
                raise ValueError(f"Regenerated direct first choice differs on case {case}")
            highest = sorted(expected.values(), reverse=True)
            fields.update(reference_choice=direct, symbolic_choice=symbolic, agreement=direct == symbolic,
                          conditional_loss_pp=100 * (highest[0] - expected.get(symbolic, 0.0)),
                          max_error=max(abs(actual[name] - value) for name, value in expected.items()),
                          top_score_gap=highest[0] - highest[1],
                          near_tie=highest[0] - highest[1] <= TIE + 2 * SCORE_TOLERANCE)
        summary[case] = fields
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prerequisites", "build", "events", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    dependencies, build, events, output = (path.resolve() for path in vars(args).values())
    toolchain = json.loads((build / "build-receipt.json").read_bytes())
    registration = json.loads((events / "development-registration.json").read_bytes())
    reference = json.loads((events / "pilot-reference.json").read_bytes())
    event_bytes = (events / "pilot-events.tsv").read_bytes()
    if (toolchain["fixture_score"] != .75 or len(registration["cases"]) != 6 or
            sha256(event_bytes).hexdigest() != registration["event_sha256"]):
        raise ValueError("Known-answer gate or registered workload check failed")
    blocks = {part.splitlines()[0].split("\t")[0]: "action\t" + part
              for part in event_bytes.decode("utf-8").split("action\t")[1:]}
    expected = [f"{case}/{action}" for case, row in registration["cases"].items() for action in row["actions"]]
    if list(blocks) != expected or list(reference) != expected or len(expected) != registration["action_count"]:
        raise ValueError("Action identities or order differ from registration")

    classpath = os.pathsep.join(map(str, (build / "classes", build / "kclasses",
                                         dependencies / f"xadd-inference-{XADD_COMMIT}/lib/*",
                                         dependencies / "kotlinc/lib/*")))
    jvm = [str(dependencies / "jdk-17.0.21.1+2/bin/java.exe"), "-Xmx2048m", "-cp", classpath]
    output.mkdir()
    receipt = {"registration": registration, "toolchain": toolchain, "heap_mib": 2048,
               "timeout_seconds": 55, "workers": 1, "actions": {}}
    path = output / "development-receipt.json"
    for name, block in blocks.items():
        start = perf_counter_ns()
        encoded, widths = partition(block, name)
        preprocess = perf_counter_ns() - start
        payload = output / (name.replace("/", "-").replace(":", "-") + ".tsv")
        payload.write_text(encoded, encoding="utf-8", newline="\n")
        result = run(jvm, payload, widths)
        ref, direct_ns = reference[name]
        result.update(reference=ref, analytical_ns=direct_ns, preprocessing_ns=preprocess,
                      encoded_intervals=len(widths), encoded_sha256=sha256(payload.read_bytes()).hexdigest())
        if "score" in result:
            result["abs_error"] = abs(result["score"] - ref)
            result["status"] = "match" if result["abs_error"] <= SCORE_TOLERANCE else "mismatch"
        receipt["actions"][name] = result
        path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(name, result["status"], len(widths), flush=True)
    receipt["cases"] = summarize(registration["cases"], receipt["actions"])
    path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
