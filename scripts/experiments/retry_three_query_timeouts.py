"""Rerun only the archived three-query timeouts with a registered longer limit."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

from summarize_three_query_benchmark import ARMS, read, summarize


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "docs/research/three-query-timeout-followup.md"
WORKER = Path(__file__).with_name("run_three_query_benchmark.py").resolve()
TIMEOUT = 240
WORKERS = 3


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(data, out, allow_nan=False, indent=2)
        out.write("\n")


def archive_inputs(registration, old_actions):
    jobs, archive = [], {}
    registration_sha = digest(registration)
    for case in read(registration)["selected"]:
        pair = case["pair"]
        for index, action in enumerate(case["action_ids"]):
            for arm in ARMS:
                name = f"{'-'.join(pair)}-{index:02}-{arm}.json"
                receipt = old_actions / name
                row = read(receipt)
                if (row["registration_sha256"], row["pair"], row["action"], row["arm"]) != (
                    registration_sha, pair, action, arm
                ):
                    raise ValueError(f"Archive receipt disagrees with registration: {name}")
                archive[name] = digest(receipt)
                if row["status"] == "timeout":
                    jobs.append({"file": name, "pair": pair, "action": action, "arm": arm})
    return jobs, archive


def retry(registration, followup_registration, destination, job):
    command = [sys.executable, str(WORKER), str(registration), str(destination), "--worker",
               "|".join(job["pair"]), job["action"], job["arm"]]
    start = perf_counter()
    try:
        process = subprocess.run(command, capture_output=True, text=True, check=False, timeout=TIMEOUT)
        if process.returncode:
            result = {"status": "error", "stderr": process.stderr}
        else:
            result = {"status": "complete", "scores": json.loads(process.stdout)}
    except subprocess.TimeoutExpired:
        result = {"status": "timeout"}
    return {**job, **result, "wall_seconds": perf_counter()-start,
            "registration_sha256": digest(registration), "followup_registration_sha256": digest(followup_registration)}


def work(registration, old_actions, archived_summary, destination):
    parent = summarize(registration, old_actions)
    if parent != read(archived_summary):
        raise ValueError("Archived receipts do not reproduce the frozen summary")
    jobs, archive = archive_inputs(registration, old_actions)
    manifest = {"protocol_sha256": digest(PROTOCOL), "registration_sha256": digest(registration),
                "archived_summary_sha256": digest(archived_summary), "archived_receipt_hashes": archive,
                "source_sha256": {"worker": digest(WORKER), "summarizer": digest(Path(__file__).with_name(
                    "summarize_three_query_benchmark.py")), "retry_orchestrator": digest(Path(__file__))},
                "wall_limit_seconds": TIMEOUT, "max_workers": WORKERS, "retry_jobs": jobs}
    destination.mkdir(parents=True, exist_ok=True)
    redo = destination / "retries"
    redo.mkdir(exist_ok=True)
    record = destination / "registration.json"
    if record.exists():
        if read(record) != manifest:
            raise ValueError("The saved follow-up registration has changed")
    else:
        write(record, manifest)

    def verify(job):
        path = redo / job["file"]
        row = read(path)
        if any(row[key] != value for key, value in job.items()) or row["followup_registration_sha256"] != digest(record):
            raise ValueError(f"Follow-up receipt does not match {path}")
        return row

    unfinished = [job for job in jobs if not (redo / job["file"]).exists()]
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(retry, registration, record, destination, job): job for job in unfinished}
        for future in as_completed(futures):
            job = futures[future]
            result = future.result()
            write(redo / job["file"], result)
            print(job["pair"], job["action"], job["arm"], result["status"], round(result["wall_seconds"], 1), flush=True)

    merged = destination / "comparison-inputs"
    merged.mkdir(exist_ok=True)
    followups = {job["file"]: verify(job) for job in jobs}
    for name, expected_hash in archive.items():
        source = old_actions / name
        if digest(source) != expected_hash:
            raise ValueError(f"Frozen archive changed during the follow-up: {name}")
        row = followups.get(name)
        shutil.copyfile(redo / name if row and row["status"] == "complete" else source, merged / name)
    extended = summarize(registration, merged)
    for key in ("median_completed_wall_seconds", "median_reference_over_envelope_wall_ratio"):
        del extended[key]
    extended.update(followup_registration_sha256=digest(record),
                    original_counts=parent["counts"], original_order_counts=parent["order_counts"],
                    followups=list(followups.values()))
    write(destination / "summary.json", extended)
    print(json.dumps({"before": parent["counts"], "after": extended["counts"],
                      "case_orders_before": parent["order_counts"], "case_orders_after": extended["order_counts"]},
                     indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "archive", "archived_summary", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    work(args.registration.resolve(), args.archive.resolve(), args.archived_summary.resolve(),
         args.destination.resolve())
