# When adaptive factor acquisition has zero gain

The three-query result identifies a case where a winning continuation needs an irrational boundary. This follow-up examines conditions under which no continuation needs to depend on the replies. It concerns the same fixed-budget probability of obtaining a strict robust certificate.

## Exact ordering for additive factor uncertainty

Suppose the only available actions reveal individual factor contributions, each exactly and at unit cost. Write the signed gap as an unknown residual in `[c₋,c₊]` plus the sum of independent contributions `wᵢUᵢ`. Each `wᵢ ≥ 0`. The normalized contributions `Uᵢ` share a scoring distribution supported on `[−1,1]`. Robust feasibility uses the whole box `[−1,1]ⁿ` and the fixed additive residual interval. The certificate requires a gap interval strictly above a positive margin or strictly below its negative. A common law for the signed contributions follows for independent uniform factors after centering, scaling and accounting for the signs of fixed composition differences.

**Proposition.** For any nonnegative budget, querying the largest available contribution widths maximizes terminal certificate probability among all adaptive policies. The same ranking applies after every admissible partial response. A mandatory first query can be scored by completing it with the largest remaining widths.

**Proof.** A fixed set of replies gives the nominal gap interval `[c₋ + S − R, c₊ + S + R]`, with observed sum `S` and residual half-width `R` equal to the sum of unrevealed widths. Consider two fixed query sets that differ only by replacing a queried weight `b` with a larger unqueried weight `a`. Couple their standardized replies using the same draw `u`. The observed sum changes by `(a−b)u`, and the remaining half-width falls by `a−b`. The new gap interval is contained in the old one for every `u ∈ [−1,1]`. Either old strict certificate implies the corresponding new certificate. The coupling preserves the laws of all observed replies. Repeated exchanges establish the top-width choice among fixed sets. For an adaptive policy, induct on the remaining budget. After fixing any first action and reply, the induction hypothesis gives an optimal static continuation consisting of the largest remaining weights, independent of the reply. The resulting fixed set cannot outperform the highest-width set. Monotonicity permits stopping on a certificate without changing the terminal score. The empty budget is the immediate certificate test.

## Certified bounds for uncertain compositions

Let an affine model with an additive residual as above approximate the actual feasible gap. Suppose a uniform bound `|D−D₀| ≤ δ` holds on every feasible initial composition and factor combination, using the same factor coordinates and an observation-independent factor-only action set. The inequality continues to hold on every slice after reveals. Each of the two robust gap endpoints differs from its nominal counterpart by at most `δ`. Selecting with the stricter margin `τ+δ` gives a lower bound on the true terminal score for any fixed policy. The relaxed margin `τ−δ` gives an upper bound. If the relaxed margin is negative, use the union of its two directional conditions. Interval containment still makes that event monotone.

Write `P₊` and `P₋` for the same top-width policy scored under the strict and relaxed margins respectively. The proposition and these endpoint bounds yield

```text
P₊ ≤ score(top-width policy under the true model) ≤ optimal adaptive score ≤ P₋.
```

Thus `P₋−P₊` is an upper bound on the adaptive gain over the static policy. A candidate first action can be ruled out if its optimistic score, computed with the same action first and the top remaining widths, lies strictly below a feasible pessimistic score. This permits a certified screen for near-additive instances with known `δ`. It leaves unresolved actions for a general scorer.

For a continuous uniform law, the density of an observed sum of at least one independent nondegenerate contribution is bounded by `1/(2w_max)`. The two margin bands have total length at most `4δ`, so the gap between strict and relaxed optimal surrogate scores is at most `min(1, 2δ/w_max)`. This statement concerns the common fixed factor action set. A share acquisition may change the coefficient vector and lies outside this guarantee. Computing `δ` can use the existing finite vertex-pair representation and shared factor endpoint extrema. Zero `δ` recovers the exact ordering proposition.

## Choosing queries and evaluating their score have different complexity

Finding an optimal policy for the additive class requires sorting the contribution widths. When the budget is part of the input, exact evaluation of the resulting probability is #P-hard. The reduction uses the known hardness of computing the volume of a unit cube cut by a positive knapsack inequality. [Hanasusanto et al., Lemma 1](https://doi.org/10.1007/s10107-015-0958-2)

Take the knapsack weights `a₁,…,aₙ > 0`, threshold `b∈(0,∑aᵢ)` and `M=∑aᵢ`. Food A has `n+1` ingredients with fixed equal shares, enforced by setting its last rank to `1/(n+1)`. One known factor contributes a constant `M`, and the other factors are independent uniforms on `[0,(n+1)aᵢ]`. Food B has three ingredients with known factors `2M, 2b, 0` in order, with its third share fixed at zero. Its first share may range from `1/2` to `1`. Its footprint therefore ranges over `[M+b,2M]`. The two selected shares are fixed, so the only eligible actions are the `n` factor reveals of A. At budget `n` and margin zero, the resulting upper gap is `∑aᵢUᵢ−b` and the lower gap is `∑aᵢUᵢ−M≤0`, with the `Uᵢ` independent unit uniforms. Terminal certification occurs exactly on the knapsack region, except that its boundary carries zero probability. This construction uses nonnegative factors, ordered shares and the existing selected-rank disclosure rule. For weights `(1,2,3)` and `b=3/2`, the exact score is `13/144`.

At a fixed small budget, the uniform sum can be scored by inclusion–exclusion over the selected coordinates. Selection itself avoids that volume calculation for every budget in the additive class. The complexity claim concerns exact probabilities with unbounded input size.

## Registered screening check

Across the eight recipe pairs in two factor-only disclosure regimes, all 91 rational two-query first-action scores lay in their certified intervals. The separate two-query scorer agreed within `5.0e-16` in probability. The bounds excluded seven actions in one fixed-midpoint-share case and excluded none in the other 15 states. The adaptive-gain bound was zero in two states and reached one in five. These results establish soundness in the tested panel and show that the nominal approximation can give loose bounds. They concern score computation under the declared law. [Protocol](additive-factor-benchmark-protocol.md) · [Action-level receipt](../../../evidence/additive-factor/receipt.json)

## Relation to published work

Stochastic score classification studies the cost of evaluating a threshold with independent Boolean tests. The question here is whether adaptive choices improve the probability of a strict robust certificate within a hard budget on continuous, exact responses. The proof uses pointwise interval containment under a coupling. The optimistic and pessimistic scores extend the conclusion to bounded nonadditivity. [Gkenosis et al.](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ESA.2018.36) · [Hellerstein et al.](https://arxiv.org/abs/2208.03810)
