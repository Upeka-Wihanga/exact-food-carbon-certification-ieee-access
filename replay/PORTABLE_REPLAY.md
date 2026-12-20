# Run the primary replay from a clean extraction

Extract this supplement into a short writable Windows path and use Python 3.12 with the pinned dependencies and Git available.
Obtain the three exact provider files listed in the source manifest inside evidence/Provider_Replay_Fresh_Review_2026-12-12.zip.
From the extracted supplement directory, run:

    python tools/verify_portable_replay.py evidence/Provider_Replay_Fresh_Review_2026-12-12.zip path/to/providers fresh-extraction
    python scripts/verify_review_cohorts.py fresh-extraction

The output directory must be new. The portable launcher checks the source archive hashes and uses the source base in the verified provider manifest for FCID registration provenance. It keeps the archived experiment code and expected outputs intact. The historical PRIMARY_REPLAY.md describes what is rerun and what is checked from archived arrays.
