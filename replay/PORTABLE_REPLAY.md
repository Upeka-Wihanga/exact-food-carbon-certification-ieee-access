# Run the primary replay from a clean extraction

Follow the [setup instructions](PRIMARY_REPLAY.md) before running either command. The nested ZIP at `evidence/Provider_Replay_Fresh_Review_2026-12-12.zip` contains both `data/manifests/source_files.json` and `requirements-windows.lock` at paths relative to its own root. Keep that ZIP intact. Replace `path/to/providers` with the directory holding the three external files and use a new output directory.
From the extracted supplement directory, run:

    python tools/verify_portable_replay.py evidence/Provider_Replay_Fresh_Review_2026-12-12.zip path/to/providers fresh-extraction
    python scripts/verify_review_cohorts.py fresh-extraction

The output directory must be new. The portable launcher checks the source archive hashes and uses the source base in the verified provider manifest for FCID registration provenance. It keeps the archived experiment code and expected outputs intact. PRIMARY_REPLAY.md describes what is rerun and what is checked from archived arrays.

For the additional stopping audit, retain fresh-extraction and follow [STOPPING_AUDIT.md](STOPPING_AUDIT.md).
