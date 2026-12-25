# Methods and validation supplement

The manuscript defines the model and propositions. This supplement collects the scoring procedure, the selected-rank observation diagnostic and the replay receipts for the supplementary evidence. [Primary replay](PRIMARY_REPLAY.md)

## Scoring procedure

```text
For each eligible first action:
    For a share action, enumerate feasible atoms under the current conditional law.
    For a factor action, eliminate unrevealed factors by box extrema.
    Construct the directional resolving intervals and polygons for each continuation.
    Refine the factor-reply axis at interval endpoints, polygon projections and density breaks.
    Form the stop score and each legal continuation score on each piece.
    Integrate the pointwise maximum under the factor law or sum it over share atoms.
Select the first action by the stated stop and tie rules.
```

Proposition 3 computes the maximum of affine continuations by sorting their slopes after the coefficients are available. Section IV-D accounts separately for geometry, continuation evaluation, crossings and eligible first actions. The 633 recipe comparisons use 211 decision states under three factor laws. The 687 sorted-envelope comparisons include those recipe states and 18 constructed states under the same three laws. The controlled symbolic comparison separately includes process startup, geometry and encoding. Its incomplete runs remain visible. [Controlled comparison protocol](evidence/end-to-end/protocol.md)

| Decision layer | Rule |
| --- | --- |
| Mathematical certificate | Certify if the upper gap is strictly negative or the lower gap strictly positive. A positive emissions margin shifts both thresholds. |
| Ideal acquisition | Select a query if the maximum score is positive. Use the fixed order among exact ties. With no eligible continuation, return the current certificate indicator. |
| Held-out comparisons | Continue while unresolved, under budget and with an available policy action. A zero maximum is eligible. See the [experiment matrix and sensitivity check](STOPPING_AUDIT.md). |
| Matched screening study | Apply a 10⁻¹² emissions margin. On the probability scale, stop at a maximum of 10⁻¹² or below and use canonical order among candidates within 10⁻¹² of that maximum. The independent six-state tolerance is 2 × 10⁻¹⁰. |
| Deployment verification | Use the larger of the configured emissions margin and the estimated roundoff margin. Numerical cushions and measured agreement support the registered checks. Analytical decision guarantees require valid score enclosures. |

## Selected-rank observations in the fresh FCID comparison

The two representative quarter-point atoms specify the expected value of possible queries. The feasible starting share band governs which replies are admissible. When the policy observes a share, the implementation intersects that band with the actual reply. The following check reconstructed every frozen start state and tested each legal initial share action using the recorded mass.

| Recipe split | Selected shares | Equal to a scoring atom | Outside the feasible band | Initial share updates checked |
| --- | ---: | ---: | ---: | ---: |
| Development | 96 | 2 | 0 | 96 |
| Holdout | 288 | 4 | 0 | 287 |

Allowing a tolerance of 10⁻¹² leaves the atom counts unchanged. One selected share was already a point. The denominator is one selected rank per food, irrespective of which action the policy chose. The last column checks that the reported share became a point observation, decremented the budget and allowed the certificate to be recomputed. The frozen coverage results were unchanged. [Input hashes and outcomes](evidence/checks/fcid-share-support.json)

From the extracted handoff root on Windows PowerShell, run the primary replay first and then use a fresh output filename.

```powershell
$replay = (Resolve-Path -LiteralPath 'fresh-extraction').Path
$env:PYTHONPATH = @("$replay/src", "$replay/scripts/stage26", "$replay/scripts") -join [IO.Path]::PathSeparator
python scripts/check_fcid_share_support.py $replay "$replay/data/raw/Recipes_WWEIA_FCID_0510.csv" "$replay/compact-inputs/fcid-pair-index.csv" "$replay/compact-inputs/factors.csv" fcid-share-support-check.json
```

The Table IV reconciliation verifies that every archived confirmed loss has a positive conservative gap above the threshold. The estimated direct-score loss and the independent bound are separate fields. [Grid reconciliation](evidence/checks/grid-closeout-reconciliation.json)

The local replay regenerated the original six-state checks, the fresh FCID results and the dependent-factor results from the archived methods. The Guan61 claims in that replay were recalculated from saved arrays and bootstrap draws. [Fresh replay receipt](evidence/checks/primary-replay-receipt.json)


## Recipe reuse across experiments

The primary FCID comparison on 24 November 2026 used fixed equal weights at the quarter and three-quarter points of the feasible interval. The comparator was selected on the 48 development pairs before the 144 holdout pairs were scored. The separate full-share regression experiment on 27 November reused known recipes for model fitting. The dates refer to project records. The dependency order is checkable in the archived designs. The pilot records the SHA-256 of the FCID confirmation design and the regression records the SHA-256 of the pilot design. The learned model entered neither primary policy scoring nor baseline selection. Its development results concern a separate experiment.

| Recipe set | Unique IDs | IDs shared with the 288 primary holdout recipes |
|---|---:|---:|
| Primary development | 96 | 0 |
| Screening | 480 | 0 |
| Three-query panel | 16 | 0 |
| Regression training | 586 | 197 |
| Regression validation | 120 | 49 |
| Regression development | 200 | 0 |
| Regression reserve | 96 | 0 |

The training and validation sets together reused 246 IDs (85.42%). Holdout status applies within each experiment. For the three-query row, intersect the union of the selected pair IDs in `evidence/three-query/registration.json` with the union of `heldout_ids` in the primary design. The [checkpoint audit](README.md) checks the other rows.

## Timing boundary for Table III

In `scripts/benchmark_matched_stopping.py`, `run_policy` uses Python's monotonic `perf_counter()` to measure elapsed seconds. Each call starts before cache construction and ends after policy execution and trace collection across scenarios for one recipe pair. The clock excludes scenario preparation and supplier response delays. Sum `elapsed_seconds` for each method across 240 pairs in `results/current/matched-stopping-screening/outcomes.json.gz`. Direct scoring, constant-event screening and combined screening took 15.509, 15.038 and 14.777 seconds respectively. The reported 4.7% reduction compares combined screening with direct scoring. These measurements describe elapsed duration on the recorded system. Hardware and scheduling can affect a fresh run.
