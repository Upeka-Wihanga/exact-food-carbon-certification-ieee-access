"""Verify fold prior provenance, initial truth containment and zero-mass mapping."""

import json
from collections import Counter, defaultdict

from food_carbon_cert.data import load_guan, load_source_manifest
from food_carbon_cert.stage26 import (
    StartingShareRegime, build_m2_factor_model, build_within_cuisine_pairs,
    make_starting_share_disclosure, normalize_guan_factor_table,
    reconstruct_guan_cohort, select_recipe_share_rank, select_share_rank,
)

from run_frozen_evaluation import ROOT, fold_share_priors


def checks():
    source = load_source_manifest(ROOT / "data/manifests/source_files.json")
    expected = source.by_category("guan_external_recipe_workbook")
    workbook = load_guan(ROOT / expected.local_expected_path, expected=expected)
    factors = normalize_guan_factor_table(workbook)
    cohort = reconstruct_guan_cohort(workbook, factors=factors)
    m2 = build_m2_factor_model(cohort.eligible_recipes, factors)
    recipes = {recipe.recipe_id: recipe for recipe in cohort.eligible_recipes}
    priors = fold_share_priors(recipes, m2.intervals)
    initial_checks = 0
    zero_cases = []
    observed_atoms = {}
    starting_support = defaultdict(Counter)
    for recipe in recipes.values():
        rank = select_recipe_share_rank(recipe, m2.intervals).rank
        truth = recipe.ingredients[rank - 1].share
        observed_atoms[recipe.recipe_id] = truth
        for regime in StartingShareRegime:
            disclosure = make_starting_share_disclosure(
                ingredient_count=len(recipe.ingredients), rank=rank,
                latent_share=truth, regime=regime,
            )
            if not disclosure.interval.contains(float(truth)):
                raise ValueError("float observation truth escaped starting interval")
            if disclosure.interval.is_point:
                category = "degenerate_no_share_action"
            else:
                eligible = sum(
                    disclosure.interval.contains(atom) and disclosure.interval.contains(float(atom))
                    for atom in priors[recipe.cuisine]
                )
                category = "empirical_support" if eligible else "uniform_fallback"
            starting_support[regime.value][category] += 1
            initial_checks += 1
        zero = [ingredient for ingredient in recipe.ingredients if ingredient.weight_g == 0]
        if zero:
            positive = tuple(i.factor_key for i in recipe.ingredients if i.weight_g > 0)
            without_zero = select_share_rank(positive, m2.intervals)
            zero_cases.append({
                "recipe_id": recipe.recipe_id, "cuisine": recipe.cuisine,
                "explicit_zero_count": len(zero),
                "zero_keys": [i.factor_key for i in zero],
                "active_rank": rank, "positive_only_rank": without_zero.rank,
                "active_key": recipe.ingredients[rank - 1].factor_key,
                "positive_only_key": without_zero.factor_key,
            })
    prior_receipts = {}
    for cuisine, atoms in priors.items():
        allowed = sorted(recipe.recipe_id for recipe in recipes.values()
                         if recipe.cuisine != cuisine)
        expected_atoms = tuple(sorted(observed_atoms[recipe_id] for recipe_id in allowed))
        if atoms != expected_atoms:
            raise AssertionError("training share law does not match allowed recipe IDs")
        prior_receipts[cuisine] = {"training_recipe_count": len(allowed),
                                   "training_recipe_ids": allowed}
    return {
        "passed_initial_recipe_regime_containment_checks": initial_checks,
        "eligible_recipes": len(recipes),
        "eligible_pairs": len(build_within_cuisine_pairs(cohort.eligible_recipes)),
        "active_factor_key_count": len(m2.intervals),
        "positive_only_factor_key_count": len({
            i.factor_key for recipe in recipes.values() for i in recipe.ingredients
            if i.weight_g > 0
        }),
        "explicit_zero_mass_occurrences": sum(row["explicit_zero_count"] for row in zero_cases),
        "selected_rank_change_when_zero_mass_is_removed": sum(
            row["active_rank"] != row["positive_only_rank"] for row in zero_cases
        ),
        "selected_factor_key_change_when_zero_mass_is_removed": sum(
            row["active_key"] != row["positive_only_key"] for row in zero_cases
        ),
        "initial_share_scoring_support_by_regime": starting_support,
        "zero_mass_details": zero_cases, "training_prior_membership": prior_receipts,
    }


if __name__ == "__main__":
    print(json.dumps(checks(), indent=2))
