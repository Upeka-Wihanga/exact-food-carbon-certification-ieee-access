# Matched symbolic replay panel

Registered 13 December 2026 before symbolic scoring for this panel. The earlier pair-7 attempt informed this follow-up.

Use three pairs from the historical six-state FCID registration. Retain pair **7** because the previous comparison left its winning score unresolved. Use the lowest registered pair ID in each of the other two factor-action strata, pairs **3** and **2**. Together they have 39 eligible first actions. This spans the registered action-count strata in a small development panel. The case-selection rule does not support population estimates.

Keep the archived canonical action order, finite share atoms, unit costs, independent uniform factor law, exact disclosures, two-query budget and 10⁻¹² emissions margin. Use the published Symbolic Bound Resolution kernel with the replay adapter, rational event constraint reduction and the 0.75 known-answer gate. Keep source revision, regenerated workload hashes, toolchain versions, and case-level resource limits in the run receipt. Record changes to encoding as separate labeled runs with equivalent event semantics checked before scoring.

Give each action a fresh JVM, an upper heap limit of 2 GiB, a 30-second wall-clock limit and one worker. Report a score only if it is finite and in [0,1]. Call it matched if its absolute difference from the analytical reference is at most 2 × 10⁻⁹. Use the archived 2 × 10⁻¹⁰ tie tolerance against the global maximum, and qualify any decision sensitive to that tolerance. Report first choice and conditional loss against the analytical maximum for complete cases. Include all timeouts, failed calls, and out-of-tolerance results. Distinguish JVM wall time, symbolic time and preprocessing, and state the scope of any runtime comparison.

## Build and replay on Windows

Save the four upstream archives in a local directory under the filenames shown. The staging command verifies their recorded SHA-256 values before extraction.

| Local name | Upstream release or revision |
| --- | --- |
| `bound.zip` | [Symbolic Bound Resolution source](https://codeload.github.com/xadd-wmi/bound_resolve/zip/d4af4a87e01d6d67b240b0fcac678499bedb6b10) |
| `java-xadd.zip` | [Companion XADD source](https://codeload.github.com/ssanner/xadd-inference/zip/eb1dea5e501375145eb7b83a7aa7746f9788398a) |
| `jdk.zip` | Microsoft Build of OpenJDK 17.0.21.1, Windows x64 ZIP. [Microsoft archive](https://learn.microsoft.com/en-us/java/openjdk/older-releases#openjdk-170211) |
| `kotlin.zip` | [Kotlin compiler 1.9.24 ZIP](https://github.com/JetBrains/kotlin/releases/download/v1.9.24/kotlin-compiler-1.9.24.zip) |

Use the pinned Python environment and the output of `verify_reviewer_replay.py` as `fresh-extraction`. Use new output directories for these commands.

```powershell
python scripts/symbolic-review/stage_prerequisites.py dependency-archives symbolic-prerequisites
python scripts/symbolic-review/build_adapter.py symbolic-prerequisites symbolic-build
python scripts/symbolic-review/regenerate_events.py fresh-extraction symbolic-events
python scripts/symbolic-review/run_panel.py symbolic-prerequisites symbolic-build symbolic-events symbolic-results
```

## Recorded panel outcome

The regenerated event file matched byte for byte across two generation calls. The fixture returned 0.75. The symbolic kernel returned **38 of 39** scores and all 38 matched. Pairs 3 and 2 completed, with all-zero scores and agreement on abstention. Pair 7's direct-reference winner again exhausted the 2 GiB Java heap. The panel therefore gives no full first-choice comparison for a positive-score case. [Build receipt](build-receipt.json) · [Event receipt](event-receipt.json) · [Panel receipt](panel-receipt.json)

### Prespecified follow-up after the panel

Run historical pair **5** separately. It is the other registered six-state case with an independently confirmed grid loss and therefore has positive scores under the historical law. Use all 13 actions in their registered order with the same encoding, limits and score criteria. Freeze this selection before running the published comparator. Keep the estimates from this targeted case separate from the three-stratum panel.

```powershell
python scripts/symbolic-review/regenerate_events.py fresh-extraction positive-events --pairs 5
python scripts/symbolic-review/run_panel.py symbolic-prerequisites symbolic-build positive-events positive-results --positive-followup
```

All 10 returned scores matched. The remaining three actions exhausted the 2 GiB Java heap, so this targeted case also yields no complete positive-score first-choice or comparative runtime result. [Positive-case receipt](positive-case-receipt.json)

### Bounded heap sensitivity check

Retry the missing winning action for pair 7 using the byte-identical reduced event file, the same compiled classes and one worker. Increase the Java heap limit from 2 to 3 GiB and set a 55-second wall limit. We chose this action because it is the only missing score for that case. Record the input hash, score or failure, and wall time. Use the original score and tie tolerances. If it matches, report the combined full-case decision check with its mixed resource limits. The check does not support a like-for-like speed comparison.

The 3 GiB run reached the wall limit without returning a score. It supplies resource-sensitivity evidence for this encoding on a CPU JVM. The complete positive-score choice comparison remains open. [Retry receipt](heap-sensitivity-receipt.json)

### Partitioned symbolic encoding

Register a separate encoding arm for all ten actions of pair 7. For each factor-first action, collect the rational x projections of the vertices of all terminal event polygons in the unit box. Split at those projections. On each positive-width interval, pull back x to the unit interval by an affine change of coordinates. Verify each pulled-back polygon against the exact rational intersection of the original region with the interval. Submit that interval to the same published integrator and continuation maximum, then weight its output by interval width. Strict boundary points have zero mass under the continuous first-factor law. Share-first actions use the original encoding. Use a fresh 2 GiB JVM per action, a 55-second wall limit, and the original numerical score and tie rules. Report preprocessing, symbolic and wall time separately. Keep this arm distinct from the original unpartitioned comparison.

All ten scores matched on pair 7. The direct and symbolic methods selected `factor:9500110000`, with zero conditional loss against the reference. Its previously missing score was calculated over 25 intervals. For a separate follow-up, freeze the same partitioned encoding and resource limits on all 13 actions of pair 5, selected because it was the other positive-score case in the prior audit. The pair-5 test starts after this registration and before any partitioned scores for it are examined.

Pair 5 also matched all 13 scores and selected `factor:1500127000`, with zero conditional loss. Its winning action used 24 intervals. The largest absolute probability differences across the full cases were 1.12 × 10⁻¹⁶ for pair 7 and 5.56 × 10⁻¹⁷ for pair 5. Both winners are separated from their runners-up by more than the historical tie and numerical comparison tolerances. The prior unpartitioned failures remain part of the record. Time fields describe the tested encoding, kernel and cases under their recorded limits. [Pair 7 receipt](partitioned-pair7-receipt.json) · [Pair 5 receipt](partitioned-pair5-receipt.json)

```powershell
python scripts/symbolic-review/run_partitioned_case.py symbolic-prerequisites symbolic-build symbolic-events partitioned-seven
python scripts/symbolic-review/run_partitioned_case.py symbolic-prerequisites symbolic-build positive-events partitioned-five --pair 5
```
