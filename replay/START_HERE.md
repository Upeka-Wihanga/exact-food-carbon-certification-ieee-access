# Exact Scoring and Adaptive Query Limits for Robust Food Carbon Certification
## Journal supplement v1.2.0

This release adds a historical FCID simulation to the [original v1.1.2 evidence](https://doi.org/10.5281/zenodo.25628730). See [README.md](README.md) for the earlier experiments.

### 1. Check the new comparisons from saved evidence

Extract this entire ZIP. From its top directory run the following commands in a fresh Python 3.12 environment. Python 3.12.16 and Windows 11 were used for numerical replay. The lock lists the versions used in that environment. For a quick check only NumPy is needed. Do not disable assertions with -O.

    python -m pip install -r requirements.txt
    python replay.py

This verifies entry hashes, the retained provider archive and all 144 sets of paired estimates and confidence limits, then checks 40 loss bounds against the saved estimates. It does not simulate new observations. The reduced traces encode trial decisions and request types with stable pair indices. They omit recipe identifiers, raw weights and factor values. The outcome columns for a given pair are in increasing world-seed order. Use followup/evidence/summary.json to inspect full precision. Each three-element array gives the estimate, lower limit and upper limit.

### 2. Regenerate the new simulation

Obtain the two files listed in followup/provider-manifest.json from the providers in references [27] and [28]. Their original filenames and versions must match the hashes. Place them together in a local directory. Choose a new empty path that does not yet exist for the work directory. Run from the extracted supplement.

    python replay.py --providers "path/to/providers" --work "path/to/new-run" --workers 4

On Windows, use a short writable work path (at most 155 characters including drive and parent folders) to allow room for the original nested filenames.

The launcher verifies the inputs and regenerates the compact index and factor table. It uses the archived base scoring code with the two local numerical amendments described in followup/amendment*.json. Only the Python code in the nested provider package is extracted for simulation. The complete 376 pair and condition combinations take several minutes depending on hardware. See the generated enhancement-study/receipt.json for the four comparisons with reference hashes, the independent trace audit and the interval checks. Full trace hashes are specific to the recorded Windows floating-point environment and text serialization. A mismatch requires inspection.

Cohort selection excludes all 2005–2010 food codes. The original additional local screen against 43 historical design files removed zero further eligible IDs. The portable reconstruction omits those private files and checks the digest of the reconstructed 127-pair roster, the exclusion counts and all outcomes. Thus the earlier local search itself is not independently replayed. The original local registration is retained as provenance. The protocol and analysis were fixed before scoring, with no external registration. No raw provider tables are redistributed.

### 3. Find the claims

| Manuscript location | Files and interpretation |
|---|---|
| Sections VI-J and VII-J, Table V | followup/Protocol.md, followup/evidence/summary.json, panel small. stop is the analytical policy with the cutoff. full is the analytical control. B4last stops only at the last opportunity and B4stop at either. hybrid starts with B4. grid9 uses midpoint scoring with stopping. |
| Section VII-J, transfer and cost | large, wide, beta, prior and new_order panels. Compare with full unless indicated. Repriced costs use the original decisions. Panels reuse data. Do not pool them. |
| Section VII-J, grid errors | followup/evidence/grid.json and followup/code/grid_audit.py. The initial strip test separated 34 contrasts. The tightened test intersects slice bounds with chord bounds, resolving all 40 contrasts across 25 distinct pairs. For a lower bound, interpolate feasible endpoint segments. For an upper bound, retain a lower and an upper affine constraint active at the midpoint. The positive part of their difference is convex and bounded by its chord. These checks use padded floating-point arithmetic. |
| Section VIII-C | The first stopping analysis is retrospective and belongs to the original ZIP. The follow-up uses separate historical records. A degenerate interval with no discordance gives no estimate of rare future losses. The broad rule requiring savings and coverage preservation against all alternatives failed. |
| Table VI, original claims | Start with README.md and PORTABLE_REPLAY.md at the supplement root. The evidence/Provider_Replay_Fresh_Review_2026-12-12.zip contains START_HERE.md and data/manifests/source_files.json for all three provider files. The original numbering and page counts in archived receipts belong to earlier snapshots. The present replay table is Table VI. |

### 4. Reproducibility boundaries

The original v1.1.2 archive retains its own notices and terms. Use replay.py as the entry point. Frozen original scripts are included for evidence and some expect the original research directory when launched directly. The historical follow-up is a simulation with actual recipe masses and modeled factor draws. No monetary costs, supplier responses or commercial outcomes were measured. The MIT license in LICENSE covers the project software and documentation. Upstream inputs and third-party works retain their own terms. Obtain source files separately from the providers listed in PRIMARY_REPLAY.md.
