# Supplement to Exact Scoring and Adaptive Query Limits for Robust Food Carbon Certification

**Journal supplement v1.1.1** · [GitHub release](https://github.com/Upeka-Wihanga/exact-food-carbon-certification-ieee-access/releases/tag/v1.1.1)

Run the [portable replay](PORTABLE_REPLAY.md) first. Then follow the [stopping audit](STOPPING_AUDIT.md) to reproduce the additional sensitivity analysis in Section VIII-C. The [release map](RELEASE_MAP.md) connects this supplement to the public software archive and lists the changes.

This archive provides methods, versioned code, registered experiments, evidence and replay instructions. Entry hashes are in `SHA256SUMS.json`. Obtain the versioned provider inputs separately using the instructions and checksums in the primary replay guide.

- [Primary claim replay](PRIMARY_REPLAY.md) gives the entry commands for regenerating the provider-derived inputs, checking the frozen two-query results and verifying the Guan61 and fresh FCID claims. Guan61 coverage is checked from archived arrays. The guide points to the separate raw-input run.
- [Methods and validation](METHODS_AND_VALIDATION.md) gives the scoring procedure, the selected-rank diagnostic and the claim receipts.
- [Additive factor replay](ADDITIVE_FACTOR_REPLAY.md) covers the ordering theorem and all 91 action bounds.
- [Three-query replay](THREE_QUERY_REPLAY.md) covers the constructed switch, the registered FCID comparison and the incomplete results.
- [Ranking proof replay](RANKING_PROOF_REPLAY.md) gives the verifier, a worked evidence file and the registered development benchmark.
- [Controlled symbolic comparison](evidence/end-to-end/protocol.md) specifies the fixed sample, matching rules, timing boundary, tolerances and resource limits.

The exploratory learned-prior source, training settings, model checkpoints, and saved development outcomes are in the provider archive. See `scripts/learn_disclosure_prior.py` and `results/current/full-share-disclosure-verified/` inside that archive. The primary replay's pinned environment covers the main analyses. Fresh CatBoost training is outside the supplied replay scope.

## Run the controlled benchmark

Use the pinned Windows Python environment. Follow [Primary replay](PRIMARY_REPLAY.md) to produce `fresh-extraction`. The [symbolic setup](evidence/symbolic/panel-protocol.md) gives the four upstream software downloads, staging command and adapter build. Use a new writable directory for each output. The benchmark uses Windows job objects for resource limits and peak committed memory. If an outer job prevents nesting, run from regular Windows PowerShell with the same pinned tools.

Normalized case files contain the share-band endpoints used by the robust extrema calculation. Taking the closure of a rounded band preserves those extrema. The two scored share values are internal quarter and three-quarter points, or the point itself for a feasible singleton. Replay regenerates the case files from the separately obtained provider inputs.

```powershell
python scripts/symbolic-review/register_end_to_end.py fresh-extraction evidence/end-to-end/protocol.md timing-inputs
python scripts/symbolic-review/benchmark_end_to_end.py run fresh-extraction symbolic-prerequisites symbolic-build timing-inputs timing-replay
python scripts/symbolic-review/summarize_end_to_end.py timing-inputs/registration.json timing-replay/benchmark-receipt.json timing-summary.json
python scripts/symbolic-review/verify_end_to_end_replay.py timing-inputs/registration.json evidence/end-to-end/benchmark-receipt.json timing-replay/benchmark-receipt.json timing-verify.json
```

The full command repeats all three pipelines twice. For a single-repeat replay of all 36 case/arm combinations, add `--repetitions 1` to the benchmark command and use the verification command directly. It checks the state registration, output hashes where both encodings are available, all jointly returned scores, and terminal decisions where both runs finish. Resource-dependent status changes remain visible. Recompute timing and memory on the review host and retain censoring when a run reaches a limit.
