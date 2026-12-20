# Ranking proof verification and benchmark replay

Sections VI-H and VII-G describe proof generation and checking of existing terminal rankings. See the [registered protocol](ranking-proof/docs/research/ranking-proof-integration-protocol.md), [workload and input hashes](evidence/ranking-proof/registration.json), [case records](evidence/ranking-proof/cases.json) and [results](evidence/ranking-proof/summary.json).

## Check a worked example

Extract the archive and use a Python 3.12 environment. From the extracted package root, install `ranking-proof/requirements-windows.lock` into that environment. Then run:

```powershell
Push-Location ranking-proof
python -m app --verify-evidence ../evidence/ranking-proof/verified-demo-evidence.json
python -m app --export-evidence --prior learned
python verify_input_precision.py
Pop-Location
```

The demo uses a constructed input and reports `verified`. The export command independently generates its evidence from the bundled demo recipe and declared replies. Proof checking uses the application's normalized factor inputs and share bounds. The third command reproduces the constructed near-tie where exact supplied decimals and normalized premises have opposite signs. A guarantee at the original input precision requires exact input preservation or conservative enclosure. Confirm the source and reliability of the input data before relying on a real-world ranking. The proof status is separate from the reported numerical result.

## Reproduce the FCID development benchmark

Prepare `fresh-extraction` with the pinned sources using [Primary replay](PRIMARY_REPLAY.md). Use a new output directory when repeating the proof benchmark. From the package root:

```powershell
Push-Location ranking-proof
python scripts/experiments/benchmark_ranking_evidence.py ../fresh-extraction ../ranking-replay
python ../scripts/verify_ranking_proof_replay.py ../evidence/ranking-proof ../ranking-replay
Pop-Location
```

The comparison checks the complete registration, per-case observations and decisions, proof status, bounds, bytes and nodes, and the two stress outcomes. Timing and the timing-dependent adoption criterion should be interpreted on the replay host. The sample contains 240 existing FCID development pairs with recorded recipe shares and simulated factor observations using seed 27800. The reported size is for the compact proof object. Verification and numerical recomputation times use in-memory evidence and exclude planning, disk I/O and process startup.

The earlier package supplies the frozen numerical workflow and preserved coverage results. The two Guan61 deposits use distinct identifiers. The versioned workbook used here is Figshare 29323547.v6, with SHA-256 `22b55adad2b463fcff60f486560c66468923323609371ddaa5b3d42ddd34b80b`. The Scientific Data article cites Figshare 32721765.v1.
