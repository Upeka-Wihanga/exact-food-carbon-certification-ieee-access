# Primary claim replay

## Evidence and replay

- `evidence/Provider_Replay_Fresh_Review_2026-12-12.zip` contains the versioned primary replay inputs. It includes the source snapshots, registrations, archived outputs, pinned environment, source checksums, `START_HERE.md` and `REVIEWER_REPLAY_INDEX.md`. Provider files are obtained separately. The compact FCID pair index and factor table regenerate locally.
- `evidence/checks/` contains the clean replay and coverage receipts, the validation fixtures and the repository test log. SHA-256 values in `SHA256SUMS.json` identify the exact handoff files.

### Run the local claim replay

Extract the handoff into a new directory. Obtain the source files at the versions in `data/manifests/source_files.json` inside the supplement. Keep the source filenames from that manifest in one local provider directory. Use the pinned Windows Python environment in `requirements-windows.lock` from the supplement and have Git on `PATH`.

```powershell
python scripts/verify_reviewer_replay.py evidence/Provider_Replay_Fresh_Review_2026-12-12.zip path/to/providers fresh-extraction
python scripts/verify_review_cohorts.py fresh-extraction
```

The first command verifies 258 supplement payload hashes and three provider hashes. It regenerates the compact FCID inputs, reruns the six-state score audit, fresh FCID confirmation and dependence studies, then checks the Guan61 claims from archived arrays and bootstrap records. The second command checks development selection, the FCID paired outcomes and percentile interval, and the Guan61 switching denominators. The authoritative FCID bootstrap seed is **27601**, used for both confirmation and interval verification. The historical design retains seed field 27303 from the upstream comparison. For a full raw-input Guan61 replay, follow the original archived instructions and runtime settings.

To repeat the 23 focused numerical checks, copy the current proof fixture into the disposable replay extraction after the manifest check, then run the two test modules. The replay and test logs record their separate scopes.

```powershell
Copy-Item -LiteralPath evidence/checks/test_nonuniform_scoring.py -Destination fresh-extraction/tests/integration/test_nonuniform_scoring.py
Push-Location fresh-extraction
$env:PYTHONPATH = (Resolve-Path src).Path
python -m pytest -q tests/integration/test_nonuniform_scoring.py tests/regression/test_numerical_false_certificates.py
Pop-Location
```

### Claim locations

| Manuscript claim | Evidence |
| --- | --- |
| Sections III–V, exact scoring and decision bounds under stated assumptions | Analytical fixtures and native equations in the manuscript. The original replay's six-state check is the independent numerical check for the registered recipe scores. |
| Table II, held-out coverage | Verified Guan61 claim arrays and bootstrap records, plus the FCID development and held-out replay. |
| Fig. 1, first-query switching | Archived first-action rates and `verify_review_cohorts.py`. |
| Tables III–IV, screening, approximate decisions and conditional losses | Saved traces and timing runs, independent grid re-audit, targeted refinement and registered loss checks indexed by the original supplement. Their replay scope varies by experiment. |
| Section VII-F, dependence and symbolic comparison | The clean replay regenerates dependent scores and loss bounds. The symbolic receipts document a separate matched partial comparison. |
| Sections VI-H and VII-G, ranking proof generation and checking | [Ranking proof replay](RANKING_PROOF_REPLAY.md) identifies the verification boundary, benchmark records and source-only example. |
