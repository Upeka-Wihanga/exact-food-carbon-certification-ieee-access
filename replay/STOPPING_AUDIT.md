# Held-out policies and retrospective stopping audit

The primary endpoint in Table II is certification after up to two unit-cost reveals. The matched timing study in Table III measures the implementation cost of a separate screened decision rule. The retrospective check below does not change the registrations, winners, time measurements or confidence intervals.

## Experiment matrix

| Evaluation | Observable scoring model | Choice among ties | When queries end |
| --- | --- | --- | --- |
| Guan61 OASA | Conditional empirical share frequencies from the seven other cuisines, nine uniform midpoints if empty. Nine uniform factor midpoints. Maximize terminal certification with one possible continuation. | Lower expected terminal width, then action ID. | Certification, budget exhaustion or no eligible action. Zero maximum allowed. |
| B4 in both holdouts | Nine midpoints on each share or factor interval. Maximize immediate certification. | Greater expected width reduction, then action ID. | Same as the two primary proposed policies. |
| FCID analytical policy | Two equal share atoms at one quarter and three quarters of each interval. Independent continuous uniform factors. Maximize terminal certification. | Share before factor, then action ID. | Certification, budget exhaustion or no eligible action. Zero maximum allowed. |
| Matched screening, direct and screened | 240 FCID development pairs × 32 worlds. Same two-query analytical scoring law within the comparison. | First canonical maximizer within tolerance. | Both arms also stop before either query when the largest modeled probability is at most 10⁻¹². |

The score tie tolerance is 10⁻¹². The separate six-state audit uses 2 × 10⁻¹⁰. The numerical emissions margin is a different quantity. Both held-out comparisons reveal recorded recipe shares and use simulated shared factors. A scoring atom does not constrain the feasible set or the actual reply. These comparisons measure complete policies, so their differences cannot identify the effect of one integration rule.

The Guan workbook [25] has 320 nonempty rows. Of the 308 parsed records with positive total mass, 61 passed both checks. Each ingredient with at least 5% of recipe mass needed a direct production factor. For these major ingredients only, the absolute difference between summed mass times factor and published production emissions divided by the absolute published total had to be at most 1%. The eight cuisine sizes are 6, 12, 8, 5, 6, 8, 10 and 6. Summing the within-cuisine combinations gives 222 pairs. The filter selects for reconstructible emissions and limits extrapolation. Source and counts are in scripts/stage26/frozen_run_manifest.json and src/food_carbon_cert/stage26/cohort.py in the provider archive.

## Sensitivity analysis after the primary experiments

The starting regimes were order only and rounded ±5, ±2 and ±1 percentage points on Guan61, and rounded ±1 percentage point on the FCID holdout. The [observation diagnostic](evidence/checks/fcid-share-support.json) counts the 288 selected ranks, including one already known. It does not count only those that a policy queried.

Replay the original proposed policy and B4 for every pair and world. Keep B4 fixed as selected in the original development comparisons. For every action taken, record the maximum certification score across eligible candidates under that policy. Truncate the sequence immediately before the first maximum at or below 10⁻¹². No action is changed before this event. The prefix ends in an uncertified state because the original policy could ask another question only while uncertified. An unaffected trajectory keeps its original terminal status. This argument identifies the exact outcome of this particular stopping change without simulating any new observations.

| Study | Policy | Original queries | Queries with low maximum | Trials affected | Queries retained | Original certificates | Certificates retained |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FCID | exact | 10,265 | 4,978 | 2,866 | 5,287 | 3,405 | 3,405 |
| FCID | B4 | 10,159 | 6,454 | 3,789 | 2,869 | 3,404 | 2,858 |
| Guan61 | OASA | 125,146 | 56,024 | 34,224 | 69,122 | 44,644 | 44,613 |
| Guan61 | B4 | 119,602 | 75,411 | 42,930 | 36,911 | 44,725 | 41,787 |

The FCID analytical policy used 4,978 fewer queries and kept its original 49.262% coverage. On Guan61, OASA used 56,024 fewer queries, with macro-average coverage moving from 52.003% to 51.977%. These point estimates concern the realized trajectories under the recorded disclosures. They do not establish that truncation is lossless on new inputs.

The count of low maxima includes every such query in the original trace. Truncating the first removes the suffix, which may include positive scores. The receipts also separate exact zeros from tolerance-level maxima and count trials affected at the first action. Counts are unweighted. Guan61 uses 222 pairs × 4 starting regimes × 100 worlds (26000–26099), with coverage averaged equally across cuisines and regimes. FCID uses 144 pairs × 48 worlds (27420–27467) and equal trial weights. Every baseline and proposed-policy outcome is compared individually with the corresponding archived array.

B4 evaluates only immediate certification. Two individually insufficient observations can jointly establish a ranking. Applying a one-step cutoff to B4 can therefore remove informative first actions. The diagnostic does not justify a new claim of superiority or evaluate a baseline designed to stop optimally. The observed query counts have no measured supplier prices or response times.

## Verification

First complete [the portable replay](PORTABLE_REPLAY.md). From the outer package directory run the following with the pinned environment and Python assertions enabled.

~~~powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python tools/check_bootstrap.py fresh-extraction
python tools/stopping_audit.py fresh-extraction fcid --jobs 4 --verify evidence/stopping/fcid.json
python tools/stopping_audit.py fresh-extraction guan --jobs 10 --verify evidence/stopping/guan.json
~~~

The last command reruns both Guan61 policies from the workbook and can take substantially longer than the primary replay. The script checks the original success indicators before summarizing the sensitivity. The trace digest covers the ordered eight-integer diagnostic rows for each trial and policy, encoded as unsigned bytes. It does not hash latent values or floating-point scores.

The historical design inherited 27303 from the upstream comparison. The implemented FCID interval used 27601. The bootstrap check independently reconstructs both intervals from paired category multiplicities and shared world indices. Both include zero. The registration is preserved.

## Assumptions and diagnostic scope

Proposition 5 compares identical feasible sets, admissible queries and terminal tests at a fixed observation state. The common finite joint share law is independent of the factors in each model. One- and two-factor marginals determine the law of every factor pair and its conditional kernels almost everywhere. Share-first paths use the same conditional shares or the same factor marginals. These statements fix each conditional maximum and its integrated first-action score. Section IV-C also shows why changing the share law would break this conclusion. At share values 1/2 and 1, the optimal continuation probabilities are 2/3 and 1. If the mass on 1 changes from 1/2 to 3/4, the share-first score changes from 5/6 to 11/12 even though all factor marginals stay fixed.

For the three-query benchmark the recorded curve intervals and candidate roots describe the pre-envelope computation. Dominated crossings need not change the optimal continuation. Total planar cells and actual winning switches were not logged and cannot be inferred from those counts. The registered completion, score and timing comparisons do not use those missing diagnostic counts.
