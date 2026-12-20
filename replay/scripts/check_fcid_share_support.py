from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import sys

import fcid_coverage_confirmation as confirmation
import matched_scoring_benchmark as benchmark
from food_carbon_cert.stage26 import ActionKind, FoodSide, apply_observation, certify_stage26_state

root, recipes, index, factors, output = map(Path, sys.argv[1:])
design_path = root / "results/current/coverage-followup/fcid-confirmation/design.json"
design = json.loads(design_path.read_bytes())
confirmation.INPUTS = benchmark.INPUTS = recipes, index, factors

pilot, _ = benchmark.fcid_states(24)
excluded = {code for pair in confirmation.pair_ids(pilot) for code in pair}
raw, attrition = benchmark.fcid_states(48 + 144 + len(excluded))
cases = [case for case, pair in zip(raw, confirmation.pair_ids(raw), strict=True)
         if not excluded.intersection(pair)][:192]
assert confirmation.pair_ids(cases) == design["development_ids"] + design["heldout_ids"]
assert [group for _, group, _ in cases] == design["categories"]
assert attrition == design["eligible_cohort"]
shares = confirmation.recipe_shares(cases)
results = {}
for label, cohort in (("development", cases[:48]), ("heldout", cases[48:])):
    counts = Counter()
    for _, _, state in cohort:
        scoring_atoms = benchmark.share_law(state, .5)
        available = {action.acquisition.side: action for action in benchmark.ordered_actions(state)
                     if action.kind is ActionKind.SHARE}
        for side, food in ((FoodSide.A, state.food_a), (FoodSide.B, state.food_b)):
            actual = shares[food.recipe_id][food.selected_rank - 1]
            atoms = [value for value, _ in scoring_atoms[side]]
            counts["selected_ranks"] += 1
            counts["outside_public_band"] += int(not food.share_interval.contains(actual))
            distance = min(abs(value - actual) for value in atoms)
            counts["at_an_atom_binary64"] += int(distance == 0)
            counts["within_1e_12_of_atom"] += int(distance <= 1e-12)
            counts["beyond_atom_span_by_1e_12"] += int(actual < min(atoms)-1e-12 or actual > max(atoms)+1e-12)
            if side in available:
                updated = apply_observation(state, available[side].acquisition, actual)
                observed = updated.food_a if side is FoodSide.A else updated.food_b
                assert observed.share_observed and observed.share_interval.is_point
                assert observed.share_interval.contains(actual) and updated.remaining_budget == 1
                certify_stage26_state(updated)
                counts["legal_share_actions_conditioned"] += 1
    assert not counts["outside_public_band"]
    results[label] = dict(counts)

report = {
    "registered_design_sha256": sha256(design_path.read_bytes()).hexdigest(),
    "reference_recipe_sha256": sha256(recipes.read_bytes()).hexdigest(),
    "regenerated_index_sha256": sha256(index.read_bytes()).hexdigest(),
    "regenerated_factor_table_sha256": sha256(factors.read_bytes()).hexdigest(),
    "starting_regime": benchmark.REGIME.value,
    "cohorts": results,
    "scope": "Retrospective diagnostic of registered starting states, once per food. Counts concern the selected rank regardless of which query was executed. The conditioning check uses each legal initial share action. No policy reranking or coverage rerun.",
}
output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report))

