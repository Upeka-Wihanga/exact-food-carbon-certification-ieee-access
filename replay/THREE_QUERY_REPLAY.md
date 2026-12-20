# Three-query scoring and replay

The [derivation](ranking-proof/docs/research/three-query-envelope-proof.md) states the assumptions, polynomial-degree argument, exact irrational switch and pairwise-marginal counterexample. The [frozen protocol](ranking-proof/docs/research/three-query-benchmark-protocol.md) specifies the eight-pair development benchmark. The registration and action outputs are in `evidence/three-query/`.

The interrupted first attempt remains in `actions/`. A reference cache reused geometry across different share replies. Conditioning each share reply with fresh geometry corrected the two observed discrepancies, and the full comparison restarted on the frozen registration. The original attempt does not contribute to the final summary, which uses `actions-corrected/`.

Use the Windows Python 3.12 environment and `ranking-proof/requirements-windows.lock`. The exact witness, independent conditioned check, and known-answer solver fixtures run without raw provider files:

```powershell
Push-Location ranking-proof
python scripts/experiments/verify_three_query_switch.py --crosscheck
python scripts/experiments/verify_three_query_solver.py --crosscheck
Pop-Location
```

To regenerate the frozen registration from the provider inputs, prepare `fresh-extraction` using [Primary replay](PRIMARY_REPLAY.md). From the package root:

```powershell
Push-Location ranking-proof
python scripts/experiments/register_three_query_benchmark.py ../fresh-extraction ../evidence/end-to-end/registration.json ../three-query-registration.json
Get-FileHash -Algorithm SHA256 ../three-query-registration.json, ../evidence/three-query/registration.json
Pop-Location
```

The hashes should match. The benchmark runner launches one worker per action and method with a 120-second wall-time limit per method worker. Running both methods on the full panel can take substantially longer than the known-answer checks. Use a fresh output directory:

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
Push-Location ranking-proof
python scripts/experiments/run_three_query_benchmark.py ../evidence/three-query/registration.json ../three-query-replay
python scripts/experiments/summarize_three_query_benchmark.py ../evidence/three-query/registration.json ../three-query-replay ../three-query-replay-summary.json
python scripts/experiments/verify_three_query_replay.py ../evidence/three-query/registration.json ../evidence/three-query/actions-corrected ../three-query-replay
Pop-Location
```

An envelope-only run can add `--method envelope`. The comparison tool retains timeouts, errors and missing statuses and checks completed scores. The numerical comparison evaluates the three-query outer integral independently and calls the project's earlier two-query reference using the same certification semantics. The synthetic checks and the FCID development panel establish method properties and numerical agreement within their respective scopes. The prior holdout evaluates the two-query policies.

The completed-run receipts retain pre-envelope interval counts and candidate root brackets. These brackets also include roots of crossings between dominated actions. The benchmark did not record total planar cell counts or filter roots by a change in the winning second action. The constructed witness separately verifies a winning irrational switch.

The post-hoc rational replay in `evidence/three-query/exact-ties.json` checks the 32 envelope scores in all five complete vectors. The command below verifies exact ties and the first-choice ordering on the complete vectors. The registered numerical comparison and censored vectors retain their original classifications.

```powershell
Push-Location ranking-proof
python scripts/experiments/verify_three_query_ties.py ../evidence/three-query/registration.json ../evidence/three-query/summary.json
Pop-Location
```
