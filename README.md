# Exact Scoring and Adaptive Query Limits for Robust Food Carbon Certification

The software compares modeled upstream food ingredient emissions under incomplete disclosure and evaluates which observations can resolve a ranking. This is the v1.2.0 software and reproducibility release for the research manuscript.

The [standalone supplement](https://github.com/Upeka-Wihanga/exact-food-carbon-certification-ieee-access/releases/tag/v1.2.0) matches the replay/ folder. Version 1.2.0 adds the [historical FCID simulation](replay/START_HERE.md), reduced traces, paired intervals and independent grid checks. Version 1.1.2 added a regression checkpoint replay and documents experiment-specific splits and elapsed timing. Version 1.1.0 added the [retrospective stopping audit](replay/STOPPING_AUDIT.md), a bootstrap seed check and the [source for the two constructed figures](replay/tools/draw_figures.py). The registered experiments and their outcomes are unchanged. See the [release map](replay/RELEASE_MAP.md) for the differences from v1.0.0.

## Historical request savings

Run the following from the repository root with Python 3.12 and NumPy.

    python replay/replay.py

See [START_HERE.md](replay/START_HERE.md) for full simulation instructions. In 5,312 simulated primary trials, early stopping reduced requests from 7,880 to 4,129 versus the analytical control. Both policies certified 2,483 trials. With wider disclosures, stopping missed 75 certificates. The broader efficiency criterion failed.

## Reproduce the manuscript claims

1. Install the pinned dependencies using Python 3.12 and [the Windows lock file](software/requirements-windows.lock).
2. Obtain the exact files in the [provider input manifest](software/data/manifests/source_files.json). The source data are acquired separately.
3. Use a short writable Windows path for the checkout and replay output. From this directory, run the portable replay and cohort checks below. The first command uses the verified provider archive's recorded source base for provenance. It checks the same frozen outputs independently of the enclosing Git checkout. The archived [primary replay guide](replay/PRIMARY_REPLAY.md) describes the underlying checks and provider inputs.

```powershell
python replay/tools/verify_portable_replay.py replay/evidence/Provider_Replay_Fresh_Review_2026-12-12.zip path/to/providers fresh-extraction
python replay/scripts/verify_review_cohorts.py fresh-extraction
```

The [methods and validation guide](replay/METHODS_AND_VALIDATION.md) explains the decision rules and the independent checks. Additional replay guides cover [three-query scoring](replay/THREE_QUERY_REPLAY.md), [additive factor results](replay/ADDITIVE_FACTOR_REPLAY.md), and [ranking proof verification](replay/RANKING_PROOF_REPLAY.md).

## Windows desktop demonstration

Start the local desktop from the `replay/ranking-proof` directory after installing its pinned Python dependencies. The app uses a constructed recipe comparison and opens a window through Tcl/Tk.

```powershell
Set-Location replay/ranking-proof
python -m app
python -m app --verify-evidence ../evidence/ranking-proof/verified-demo-evidence.json
```

The second command independently checks the supplied example evidence under its declared model and margin. The desktop demonstration is optional for experiment replay.

## Snapshot

See [provenance and permissions](PROVENANCE.md) for exact input sources, checksums, and license scope. The [release manifest](RELEASE-MANIFEST.json) records the checked files. The software license is in [LICENSE](LICENSE).
