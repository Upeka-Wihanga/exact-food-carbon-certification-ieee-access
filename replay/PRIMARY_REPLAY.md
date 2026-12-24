# Primary claim replay

## Evidence and replay

- `evidence/Provider_Replay_Fresh_Review_2026-12-12.zip` contains the versioned primary replay inputs. It includes the source snapshots, registrations, archived outputs, pinned environment, source checksums, `START_HERE.md` and `REVIEWER_REPLAY_INDEX.md`. Provider files are obtained separately. The compact FCID pair index and factor table regenerate locally.
- `evidence/checks/` contains the clean replay and coverage receipts, the validation fixtures and the repository test log. SHA-256 values in `SHA256SUMS.json` identify the exact handoff files.

### Run the local claim replay

1. Extract this journal supplement into a short, writable Windows directory. Run the commands below from its root, where `tools/` and `evidence/` appear together.
2. Open the nested archive [Provider_Replay_Fresh_Review_2026-12-12.zip](evidence/Provider_Replay_Fresh_Review_2026-12-12.zip) in `evidence/`. Read the two entries below relative to the **root of that ZIP**. Keep the ZIP intact for the launcher.
   - `data/manifests/source_files.json` lists the three external inputs. Obtain them separately, keep each `expected_filename`, and place all three together in one provider directory. The launcher checks their SHA-256 values.
   - `requirements-windows.lock` pins the primary replay dependencies. Use this file with a Python 3.12 environment and put Git on `PATH`. The separate lock in `ranking-proof/` applies to the proof workflow.
3. Replace `path/to/providers` below with the provider directory, quoting paths that contain spaces. Choose a new output directory for `fresh-extraction`. The launcher creates it and extracts the verified provider archive there. Use that same directory in the second command.

```powershell
python tools/verify_portable_replay.py evidence/Provider_Replay_Fresh_Review_2026-12-12.zip path/to/providers fresh-extraction
python scripts/verify_review_cohorts.py fresh-extraction
```

The first command verifies 255 provider archive payload hashes and three provider hashes. It regenerates the compact FCID inputs, reruns the six-state score audit, fresh FCID confirmation and dependence studies, then checks the Guan61 claims from archived arrays and bootstrap records. The second command checks development selection, the FCID paired outcomes and percentile interval, and the Guan61 switching denominators. The authoritative FCID bootstrap seed is **27601**, used for both confirmation and interval verification. The historical design retains seed field 27303 from the upstream comparison. Repeating only the 5,000 bootstrap draws with that field gives [−0.227880, +0.279851] pp, versus [−0.241563, +0.278783] pp with 27601. The point estimate and decision are unchanged. See [the audit](STOPPING_AUDIT.md). For a full raw-input Guan61 replay, follow the original archived instructions and runtime settings.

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
| Figs. 1 and 2, constructed examples | Run the optional [figure script](tools/draw_figures.py) in a writable folder with ReportLab 4.4.10. |
| Fig. 3, first-query switching | Archived first-action rates and `verify_review_cohorts.py`. |
| Tables III–IV, screening, approximate decisions and conditional losses | Saved traces and timing runs, independent grid re-audit, targeted refinement and registered loss checks indexed by the original supplement. Their replay scope varies by experiment. |
| Section VII-F, dependence and symbolic comparison | The clean replay regenerates dependent scores and loss bounds. The symbolic receipts document a separate matched partial comparison. |
| Sections VI-H and VII-G, ranking proof generation and checking | [Ranking proof replay](RANKING_PROOF_REPLAY.md) identifies the verification boundary, benchmark records and source-only example. |
