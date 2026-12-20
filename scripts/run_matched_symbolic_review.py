"""Run the registered FCID pair-7 symbolic-comparator follow-up."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns


def evaluate(inequality, point):
    a, b, c = inequality
    x, y = point
    return a * x + b * y + c


def clip(rows):
    polygon = [tuple(map(Fraction, p)) for p in ((0, 0), (1, 0), (1, 1), (0, 1))]
    for row in rows:
        result = []
        for start, end in zip(polygon, polygon[1:] + polygon[:1]):
            a, b = evaluate(row, start), evaluate(row, end)
            if a <= 0:
                result.append(start)
            if a * b < 0:
                weight = a / (a - b)
                result.append(tuple(x + weight * (y - x) for x, y in zip(start, end)))
        polygon = result
    return polygon


def encode_region(region, dimension):
    fields = region.split(";")[1:]
    rows = [tuple(map(Fraction, value.split(","))) for value in fields]
    if any(a == b == 0 and c >= 0 for a, b, c in rows):
        return "region;0,0,1"
    if dimension == 0:
        return region

    # In one continuous dimension all nonconstant rows use the same axis.
    if dimension == 1:
        assert all(a == 0 for a, _, _ in rows) or all(b == 0 for _, b, _ in rows)
    vertices = clip(rows)
    doubled_area = sum(x * v - y * u for (x, y), (u, v) in
                       zip(vertices, vertices[1:] + vertices[:1]))
    if doubled_area == 0:
        return "region;0,0,1"

    keep = []
    supporting = []
    for field, row in zip(fields, rows, strict=True):
        if row[:2] != (0, 0) and len({p for p in vertices if evaluate(row, p) == 0}) >= 2:
            keep.append(field)
            supporting.append(row)
    reduced = clip(supporting)
    if set(reduced) != set(vertices):
        raise ValueError("Reduced event has different rational vertices")
    return ";".join(["region", *keep])


def reduced_encoding(content):
    modified = []
    for line in content.splitlines():
        fields = line.split("\t")
        if fields[0] == "event":
            fields[3:] = [encode_region(region, int(fields[1])) for region in fields[3:]]
        modified.append("\t".join(fields))
    return "\n".join(modified) + "\n"


def run_action(job, timeout=15):
    jvm, output, name, expected = job
    started = perf_counter_ns()
    try:
        process = subprocess.run([*jvm, "FcidPilot", str(output)], capture_output=True,
                                 text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return name, {"status": "timeout", "reference": expected[0],
                      "wall_ns": perf_counter_ns() - started}
    row = {"status": "error", "reference": expected[0], "reference_ns": expected[1],
           "wall_ns": perf_counter_ns() - started}
    scores = [line.split("\t") for line in process.stdout.splitlines() if line.startswith("SCORE\t")]
    if process.returncode or len(scores) != 1 or scores[0][1] != name:
        row["diagnostic"] = (process.stderr or process.stdout)[:1600]
    else:
        actual = float(scores[0][2])
        row.update(score=actual if isfinite(actual) else None, symbolic_ns=int(scores[0][3]))
        row["status"] = ("match" if isfinite(actual) and 0 <= actual <= 1 and
                         abs(actual - expected[0]) <= 2e-9 else "mismatch")
    return name, row


def first_choice(scores):
    best = max(scores.values())
    return next((key for key, score in scores.items() if best - score <= 2e-10), None) if best > 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path, help="Existing Windows comparator pilot directory")
    parser.add_argument("output", type=Path, help="New follow-up receipt directory")
    args = parser.parse_args()
    pilot, output = args.pilot.resolve(), args.output.resolve()
    output.mkdir()
    events, reference = pilot / "pilot-events.tsv", pilot / "pilot-reference.json"
    companion = pilot / "xadd-inference-eb1dea5e501375145eb7b83a7aa7746f9788398a"
    java = pilot / "jdk-17.0.21.1+2/bin/java.exe"
    classpath = os.pathsep.join(map(str, [pilot / "classes", pilot / "kclasses", companion / "lib/*",
                                           pilot / "kotlinc/lib/*"]))
    jvm = [str(java), "-Xmx768m", "-cp", classpath]
    known = subprocess.run([*jvm, "KnownAnswer"], capture_output=True, check=True, text=True, timeout=15)
    if "PUBLISHED_BOUND_RESOLUTION_ADAPTIVE_SCORE=0.75" not in known.stdout:
        raise ValueError("Known-answer check failed")
    expected = {key: value for key, value in json.loads(reference.read_bytes()).items()
                if key.startswith("7/")}
    assert len(expected) == 10 and max(v[0] for v in expected.values()) > 0
    blocks = {part.splitlines()[0].split("\t")[0]: "action\t" + part
              for part in events.read_text().split("action\t")[1:] if part.startswith("7/")}
    assert list(expected) == list(blocks)
    receipt = {"known_answer": .75, "source_hashes": {
        p.name: sha256(p.read_bytes()).hexdigest() for p in (events, reference, pilot / "kclasses/FcidPilot.class")},
        "arms": {}}
    for arm in ("original", "reduced"):
        folder = output / arm
        folder.mkdir()
        jobs, preprocessing = [], {}
        for name, content in blocks.items():
            target = folder / (name.replace("/", "-").replace(":", "-") + ".tsv")
            started = perf_counter_ns()
            encoded = reduced_encoding(content) if arm == "reduced" else content
            preprocessing[name] = perf_counter_ns() - started
            target.write_text(encoded, encoding="utf-8", newline="\n")
            jobs.append((jvm, target, name, expected[name]))
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows = dict(pool.map(run_action, jobs))
        for name, row in rows.items():
            row["preprocessing_ns"] = preprocessing[name]
        counts = dict(Counter(row["status"] for row in rows.values()))
        result = {"counts": counts, "actions": rows}
        if counts == {"match": 10}:
            exact = {name: value[0] for name, value in expected.items()}
            symbolic = {name: row["score"] for name, row in rows.items()}
            picked = first_choice(symbolic)
            result.update(reference_choice=first_choice(exact), symbolic_choice=picked,
                          conditional_loss_pp=100 * (max(exact.values()) - exact[picked]))
        receipt["arms"][arm] = result
        (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(arm, counts, flush=True)


if __name__ == "__main__":
    main()
