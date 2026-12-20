"""Run a mathematically equivalent partitioned symbolic encoding on a registered case."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from hashlib import sha256
import json
from math import fsum, isfinite
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from build_adapter import XADD_COMMIT

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_matched_symbolic_review import clip, first_choice, reduced_encoding


def decode(region):
    return [tuple(map(Fraction, term.split(","))) for term in region.split(";")[1:]]


def decimal(value):
    with localcontext() as context:
        context.prec = 35
        return format(Decimal(value.numerator) / Decimal(value.denominator), "f")


def pullback(region, left, right):
    width = right - left
    transformed = [(a * width, b, c + a * left) for a, b, c in region]
    clipped = clip([*region, (Fraction(-1), Fraction(0), left),
                    (Fraction(1), Fraction(0), -right)])
    mapped = {(left + width * x, y) for x, y in clip(transformed)}
    if mapped != set(clipped):
        raise ValueError("Pullback changes rational event geometry")
    constraints = [",".join(map(decimal, row)) for row in dict.fromkeys(transformed)]
    return ";".join(["region", *constraints])


def partition(content, name):
    lines = [line.split("\t") for line in content.splitlines()]
    if lines[0][2] == "0":
        return reduced_encoding(content), {name: Fraction(1)}
    events = {i: (decode(fields[3]), decode(fields[4]))
              for i, fields in enumerate(lines) if fields[0] == "event"}
    knots = sorted({Fraction(0), Fraction(1),
                    *(x for regions in events.values() for region in regions for x, _ in clip(region))})
    blocks, widths = [], {}
    for index, (left, right) in enumerate(zip(knots, knots[1:])):
        label = f"{name}/{index}"
        widths[label] = right - left
        modified = [f"action\t{label}\t1"]
        for i, fields in enumerate(lines[1:], 1):
            if i in events:
                fields = [*fields[:3], *(pullback(region, left, right) for region in events[i])]
            modified.append("\t".join(fields))
        blocks.append(reduced_encoding("\n".join(modified)))
    if sum(widths.values()) != 1:
        raise ValueError("Partition does not cover the unit interval")
    return "".join(blocks), widths


def run(jvm, path, weights, timeout=55):
    start = perf_counter_ns()
    try:
        execution = subprocess.run([*jvm, "FcidPilot", str(path)], capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "wall_ns": perf_counter_ns() - start}
    row = {"wall_ns": perf_counter_ns() - start}
    if execution.returncode:
        return row | {"status": "error", "diagnostic": execution.stderr[:1500]}
    scores = [line.split("\t") for line in execution.stdout.splitlines() if line.startswith("SCORE\t")]
    if [part[1] for part in scores] != list(weights):
        return row | {"status": "error", "diagnostic": "Unexpected symbolic interval output"}
    values = [float(part[2]) for part in scores]
    if not all(isfinite(score) and 0 <= score <= 1 + 2e-12 for score in values):
        return row | {"status": "error", "diagnostic": "Non-finite or out-of-range interval score"}
    return row | {"score": fsum(float(w) * score for w, score in zip(weights.values(), values, strict=True)),
                  "symbolic_ns": sum(int(part[3]) for part in scores), "intervals": len(values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prerequisites", "build", "events", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--pair", type=int, choices=(7, 5), default=7)
    args = parser.parse_args()
    dependencies, build, events, output = (p.resolve() for p in (args.prerequisites, args.build, args.events, args.output))
    fixture = json.loads((build / "build-receipt.json").read_bytes())
    if fixture["fixture_score"] != .75:
        raise ValueError("Known-answer build required")
    includes = os.pathsep.join(map(str, (build / "classes", build / "kclasses",
                                         dependencies / f"xadd-inference-{XADD_COMMIT}/lib/*",
                                         dependencies / "kotlinc/lib/*")))
    jvm = [str(dependencies / "jdk-17.0.21.1+2/bin/java.exe"), "-Xmx2048m", "-cp", includes]
    event_file = events / "pilot-events.tsv"
    prefix = f"{args.pair}/"
    blocks = {part.splitlines()[0].split("\t")[0]: "action\t" + part
              for part in event_file.read_text(encoding="utf-8").split("action\t")[1:] if part.startswith(prefix)}
    references = json.loads((events / "pilot-reference.json").read_bytes())
    if len(blocks) != {7: 10, 5: 13}[args.pair] or list(blocks) != [key for key in references if key.startswith(prefix)]:
        raise ValueError(f"Workload differs from the registered actions for pair {args.pair}")
    output.mkdir()
    rows = {}
    for name, block in blocks.items():
        start = perf_counter_ns()
        code, weights = partition(block, name)
        elapsed = perf_counter_ns() - start
        path = output / (name.replace("/", "-").replace(":", "-") + ".tsv")
        path.write_text(code, encoding="utf-8", newline="\n")
        result = run(jvm, path, weights)
        reference = references[name][0]
        result.update(reference=reference, preprocessing_ns=elapsed,
                      encoded_sha256=sha256(path.read_bytes()).hexdigest())
        if "score" in result:
            result["status"] = "match" if abs(result["score"] - reference) <= 2e-9 else "mismatch"
        rows[name] = result
        print(name, result["status"], len(weights), flush=True)
    report = {"build": fixture, "pair": args.pair, "heap_mib": 2048, "timeout_seconds": 55,
              "event_sha256": sha256(event_file.read_bytes()).hexdigest(), "actions": rows}
    if all("score" in row for row in rows.values()):
        exact = {key: row["reference"] for key, row in rows.items()}
        symbolic = {key: row["score"] for key, row in rows.items()}
        selected = first_choice(symbolic)
        report.update(reference_choice=first_choice(exact), symbolic_choice=selected,
                      conditional_loss_pp=100 * (max(exact.values()) - exact.get(selected, 0.0)))
    (output / "partition-receipt.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
