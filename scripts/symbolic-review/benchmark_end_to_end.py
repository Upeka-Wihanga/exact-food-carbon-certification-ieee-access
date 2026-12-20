"""Run the three registered pipelines from a frozen state to the first decision."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns


ARMS = ("analytical", "unpartitioned", "partitioned")
TRIALS = 2
CASE_SECONDS = 60
ACTION_SECONDS = 20
MEMORY_BYTES = 4 * 1024 ** 3
TIE = 1e-12
MATCH = 2e-9


def first_choice(scores):
    best = max(scores.values())
    return next((action for action, score in scores.items() if best - score <= TIE), None) if best > TIE else None


def emit(fields):
    print(json.dumps(fields, allow_nan=False), flush=True)


def analytical_score(continuations):
    value = float(continuations.exact())
    if not isfinite(value) or not -TIE <= value <= 1 + TIE:
        raise ValueError("Analytical probability is outside its allowed numerical range")
    return {"score": value}


def worker(args):
    if not sys.stdin.buffer.readline():
        raise RuntimeError("Missing benchmark supervisor")
    sys.path[:0] = [str(args.extraction / name) for name in ("src", "scripts/stage26", "scripts")]
    from audit_fcid_two_query import ordered_actions
    from adaptivity_bound import Continuations
    from food_carbon_cert.disclosure import ShareInterval
    from food_carbon_cert.stage26 import ActionKind, Stage26FoodState, Stage26PairState
    from food_carbon_cert.uncertainty import FactorInterval
    from matched_scoring_benchmark import share_law
    from two_query_reference import Reference

    def food(fields):
        return Stage26FoodState(fields["recipe_id"], fields["factor_keys"], fields["selected_rank"],
                                ShareInterval(*fields["share_bounds"]), share_observed=fields["share_observed"])

    fields = json.loads(args.state.read_bytes())
    state = Stage26PairState(food(fields["food_a"]), food(fields["food_b"]),
                             {key: FactorInterval(*item) for key, item in fields["factor_intervals"].items()},
                             frozenset(fields["observed_factor_keys"]), fields["budget"], fields["spent"])
    actions = ordered_actions(state)
    reference = Reference(state, actions, share_law(state, .5))
    if args.arm != "analytical":
        from build_adapter import XADD_COMMIT
        from regenerate_events import action_lines
        from run_partitioned_case import partition, reduced_encoding, run

        classpath = os.pathsep.join(map(str, (args.build / "classes", args.build / "kclasses",
                                             args.prerequisites / f"xadd-inference-{XADD_COMMIT}/lib/*",
                                             args.prerequisites / "kotlinc/lib/*")))
        jvm = [str(args.prerequisites / "jdk-17.0.21.1+2/bin/java.exe"), "-Xmx2048m", "-XX:ActiveProcessorCount=1",
               "-cp", classpath]

    scores = {}
    for action in actions:
        action_started = perf_counter_ns()
        continuation = Continuations(reference, action)
        name = action.action_id
        if args.arm == "analytical":
            item = analytical_score(continuation)
        else:
            raw = "\n".join(action_lines(name, continuation, action.kind is ActionKind.FACTOR)) + "\n"
            if args.arm == "partitioned":
                code, weights = partition(raw, name)
            else:
                code, weights = reduced_encoding(raw), {name: Fraction(1)}
            args.event_file.write_text(code, encoding="utf-8", newline="\n")
            item = run(jvm, args.event_file, weights, timeout=ACTION_SECONDS)
            item.update(encoded_intervals=len(weights), encoded_sha256=sha256(code.encode()).hexdigest(),
                        common_event_sha256=sha256(raw.encode()).hexdigest())
            if "OutOfMemoryError" in item.get("diagnostic", ""):
                item["status"] = "heap_error"
        item.update(action=name, action_wall_ns=perf_counter_ns() - action_started)
        if "score" in item:
            scores[name] = item["score"]
        emit(item)
    emit({"finished": True, "choice": first_choice(scores) if len(scores) == len(actions) else None})


def supervised(command, env):
    from windows_job import ProcessTree

    with ProcessTree(MEMORY_BYTES) as tree:
        started = perf_counter_ns()
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              env=env) as process:
            try:
                tree.attach(process.pid)
            except OSError:
                process.kill()
                process.communicate()
                raise
            timeout = False
            try:
                console, errors = process.communicate(b"run\n", timeout=CASE_SECONDS - (perf_counter_ns() - started) / 1e9)
            except subprocess.TimeoutExpired:
                timeout = True
                tree.terminate()
                console, errors = process.communicate()
            wall = perf_counter_ns() - started
            peak = tree.peak_bytes()
    return console, {"wall_ns": wall, "peak_job_commit_bytes": peak, "case_timeout": timeout,
                     "worker_returncode": process.returncode, "worker_error": errors.decode(errors="replace")[:2000]}


def summarize_run(outcome, console, expected):
    records = [json.loads(line) for line in console.splitlines() if line.startswith(b"{") and line.endswith(b"}")]
    observed = {row.pop("action"): row for row in records if "action" in row}
    if not set(observed) <= set(expected):
        raise ValueError("An unregistered action was returned")
    terminal = next((row for row in records if row.get("finished")), {})
    missing = "case_timeout" if outcome["case_timeout"] else "worker_error"
    rows = {}
    for action, reference in expected.items():
        row = observed.get(action, {"status": missing})
        row["reference"] = reference
        if "score" in row:
            row["absolute_error"] = abs(reference - row["score"])
            row["status"] = "match" if row["absolute_error"] <= MATCH else "mismatch"
        rows[action] = row
    outcome["actions"] = rows
    outcome["status_counts"] = dict(Counter(row["status"] for row in rows.values()))
    outcome["complete"] = bool(terminal) and not outcome["worker_returncode"] and all("score" in row for row in rows.values())
    if outcome["complete"]:
        ranked = sorted(expected.values(), reverse=True)
        predicted = first_choice({action: row["score"] for action, row in rows.items()})
        if terminal["choice"] != predicted:
            raise ValueError("Timed worker and supervised decision differ")
        outcome.update(choice=predicted, reference_choice=first_choice(expected),
                       agrees=predicted == first_choice(expected),
                       conditional_loss_pp=100 * (ranked[0] - expected.get(predicted, 0.0)),
                       near_tie=ranked[0] - ranked[1] <= TIE + 2 * MATCH, reference_top_gap=ranked[0] - ranked[1])
    return outcome


def benchmark(args):
    args.output.mkdir()
    known_answer = json.loads((args.build / "build-receipt.json").read_bytes())
    registration_bytes = (args.registration / "registration.json").read_bytes()
    registration = json.loads(registration_bytes)
    cases = registration["cases"]
    if known_answer["fixture_score"] != .75 or len(cases) != 12:
        raise ValueError("Known-answer gate or case registration failed")
    for case, expected in cases.items():
        if sha256((args.registration / f"{case}.json").read_bytes()).hexdigest() != expected["state_sha256"]:
            raise ValueError(f"Frozen state changed in {case}")
    environment = os.environ | {name: "1" for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                                                         "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
    environment["PYTHONHASHSEED"] = "0"
    report = {"registration_sha256": sha256(registration_bytes).hexdigest(), "toolchain": known_answer,
              "python": platform.python_version(), "system": platform.platform(), "processor": platform.processor(),
              "trials": args.repetitions, "case_timeout_seconds": CASE_SECONDS, "symbolic_action_timeout_seconds": ACTION_SECONDS,
              "job_memory_bytes": MEMORY_BYTES, "symbolic_heap_mib": 2048, "runs": []}
    output = args.output / "benchmark-receipt.json"
    for repetition in range(args.repetitions):
        for index, (case, expected) in enumerate(cases.items()):
            rotate = (index + repetition) % len(ARMS)
            for arm in ARMS[rotate:] + ARMS[:rotate]:
                command = [sys.executable, __file__, "worker", str(args.extraction), str(args.prerequisites), str(args.build),
                           str(args.registration / f"{case}.json"), str(args.output / "event.tsv"), arm]
                console, outcome = supervised(command, environment)
                outcome.update(case=case, arm=arm, repetition=repetition + 1)
                result = summarize_run(outcome, console, expected["scores"])
                report["runs"].append(result)
                output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                print(repetition + 1, case, arm, result["status_counts"], round(result["wall_ns"] / 1e9, 2), flush=True)
                if arm == "analytical" and result["complete"] and any(
                        row["absolute_error"] > 2e-10 for row in result["actions"].values()):
                    raise ValueError(f"Analytical score failed the archived-reference check for {case}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, paths in (("run", ("registration", "output")), ("worker", ("state", "event_file"))):
        subparser = commands.add_parser(command)
        for name in ("extraction", "prerequisites", "build", *paths):
            subparser.add_argument(name, type=lambda value: Path(value).resolve())
        if command == "worker":
            subparser.add_argument("arm", choices=ARMS)
        else:
            subparser.add_argument("--repetitions", type=int, choices=(1, TRIALS), default=TRIALS,
                                   help="Use one repetition for a shorter replay of the complete panel")
    args = parser.parse_args()
    (worker if args.command == "worker" else benchmark)(args)
