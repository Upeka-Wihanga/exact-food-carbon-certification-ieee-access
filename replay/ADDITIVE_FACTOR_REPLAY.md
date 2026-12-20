# Replay for the factor-only acquisition results

The [proof](ranking-proof/docs/research/additive-factor-acquisition.md) states the model for the all-budget fixed order, the near-additive certificate and the knapsack-volume construction. It assumes exact unit-cost factor reveals and a common independent standardized scoring law for the additive coordinates. The rational controls use two finite laws. The continuous tests integrate independent uniforms on their declared boxes.

Use the pinned Python environment in `ranking-proof/requirements-windows.lock`. Run the following from the extracted handoff. The recipe test consumes the archived registered state encodings. To regenerate those from provider inputs first, follow [Three-query replay](THREE_QUERY_REPLAY.md).

```powershell
Push-Location ranking-proof
python scripts/experiments/verify_additive_factor_acquisition.py
python scripts/experiments/benchmark_additive_factor_acquisition.py ../evidence/three-query/registration.json docs/research/additive-factor-benchmark-protocol.md ../additive-factor-replay.json
Get-FileHash -Algorithm SHA256 ../additive-factor-replay.json, ../evidence/additive-factor/receipt.json
Pop-Location
```

The registered factor-only development comparison covers two disclosure regimes on eight recipe pairs. It uses the same eligibility in the enclosure and each reference. All 91 rational two-query scores lie in the reported bounds. Seven safe exclusions occur in one fixed-midpoint case. Other case states keep every action and some bounds reach the full unit interval. The separate numeric reference uses the earlier two-query code. The held-out results and registered three-query timings are included in their respective evidence records.
