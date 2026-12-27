# Release map

## Version 1.2.0

The [historical FCID study](START_HERE.md) adds the two-query stopping experiment and its verification materials. The [v1.1.2 release](https://doi.org/10.5281/zenodo.25628730) supplies the earlier evidence. The nested provider archive is byte-identical. Table V now reports request counts. The replay summary is Table VI. Earlier documents use the numbering in effect at the time.

## Version 1.1.2

The [journal supplement](https://github.com/Upeka-Wihanga/exact-food-carbon-certification-ieee-access/releases/tag/v1.1.2) adds a checkpoint replay and clarifies timing and recipe reuse. Compare the [previous archive](https://doi.org/10.5281/zenodo.25621729). The registered designs, nested archive, scoring algorithms and outcome files are identical. The manifest covers every replay file except itself.

## Version 1.1.1

This maintenance release updates the Python version declarations from 0.1.0 to 1.1.1, documentation, citation metadata and checksums. The algorithms, experiment inputs, results and nested provider replay are unchanged from [v1.1.0](https://doi.org/10.5281/zenodo.25610569).

The previous ZIP was the journal supplement for [v1.1.1](https://github.com/Upeka-Wihanga/exact-food-carbon-certification-ieee-access/releases/tag/v1.1.1). The companion archive on Zenodo and the GitHub tag contain the same files under replay/. The public release asset is the standalone supplement. Verify its SHA-256 against RELEASE-MANIFEST.json at the root of the companion. No manuscript or raw provider file is distributed here.

To reproduce the two constructed illustrations, use a separate plotting environment with Python 3.12 and ReportLab 4.4.10. From the supplement directory run *python tools/draw_figures.py*. The script checks the feasible endpoints, the threshold at 6 and the last of the nine midpoint nodes. It creates two vector PDFs. The cuisine chart is now Fig. 3. The plotting package is optional for numerical replay.

## Original version

The [public software, v1.0.0](https://doi.org/10.5281/zenodo.25451194) is the frozen baseline. Its companion ZIP (MD5 0ff416f403809e2a865a2dc0202418a9) includes the 319 entries of the [GitHub v1.0.0 supplement asset](https://github.com/Upeka-Wihanga/exact-food-carbon-certification-ieee-access/releases/tag/v1.0.0) under replay/. Each of those 319 files, including SHA256SUMS.json, matched byte for byte before this revision. The original supplement SHA-256 was 433fca0a6f05aaaded7544c586cd382d587821ed65b75f87f2a4c63f9184c7f6.

## Journal supplement revision of 24 December 2026

Use the enclosed supplement for Sections VI–VIII. The experimental code, protocols, registrations, historical results and source hash requirements remain unchanged. The additional [retrospective audit](STOPPING_AUDIT.md) includes its own scripts and expected counts. Its results supplement Table II. No development or holdout assignments changed.

The refreshed provider ZIP retains its original filename for compatibility with the replay scripts. Its new SHA-256 is 58eafe86ab49156cd26f5e71b56a2c28f069c778b7380f1a651eac1c7456d526. The manifest covers 255 payloads. Nonexperimental project management documents were omitted and navigation was updated. Both deeper experiment ZIPs retain their original hashes. All changes to the provider ZIP outside its manifest concern Markdown documentation.

The [current provider receipt](evidence/checks/primary-replay-receipt.json) records the rebuilt input check. The prior receipts under evidence/checks/historical/ refer to the original provider archive with 258 payloads. Other archived run logs and timings describe their own source snapshots. Use the top-level SHA256SUMS.json for this revision. Provider data remain separate and subject to their respective terms.
