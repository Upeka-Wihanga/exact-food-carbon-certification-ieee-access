"""Register and audit six recipe-derived states without Guan61 outcomes."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from decimal import Decimal
from itertools import combinations, product
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from food_carbon_cert.data import sha256_file
from food_carbon_cert.disclosure import ShareInterval
from food_carbon_cert.stage26 import (
    ActionKind, FoodSide, Stage26FoodState, Stage26PairState, StartingShareRegime,
    apply_observation, available_actions, make_starting_share_disclosure,
    select_share_rank, state_value,
)
from food_carbon_cert.uncertainty import FactorInterval

from two_query_reference import Reference, area, integrate_max


ROOT = Path(__file__).resolve().parents[2]
STAGE18 = ROOT / "historical_preflight/results/windows-stage18"
INPUTS = (
    ROOT / "data/raw/Recipes_WWEIA_FCID_0510.csv",
    STAGE18 / "inputs/Stage18_1_FCID_Action_Results.csv",
    STAGE18 / "generated/Stage18_6_FCID_Factor_Variability_Audit.csv",
)
MARGIN = 1e-12
TOLERANCE = 2e-10


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def dump(path, payload):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")


def eligible_states():
    pairs = {}
    for row in rows(INPUTS[1]):
        pairs[int(row["sample_index"])] = row["food_A"], row["food_B"]
    required_foods = {food for pair in pairs.values() for food in pair}
    by_food = defaultdict(lambda: defaultdict(Decimal))
    for row in rows(INPUTS[0]):
        if (row["Food_Code"] not in required_foods or row["Mod_Code"] != "0"
                or row["WWEIA_0510_IND"] != "1"):
            continue
        if row["FCID_Code"] and row["Commodity_Weight"]:
            mass = Decimal(row["Commodity_Weight"])
            if mass > 0:
                code = str(int(Decimal(row["FCID_Code"])))
                by_food[row["Food_Code"]][code] += mass
    intervals = {}
    for row in rows(INPUTS[2]):
        mean = float(row["mean"])
        deviation = float(row["scaled_sd"]) if row["scaled_sd"] else float("nan")
        lower, upper = ((max(0, mean - deviation), mean + deviation)
                        if np.isfinite(deviation) else (.75 * mean, 1.25 * mean))
        intervals[str(int(Decimal(row["code"])))] = FactorInterval(lower, upper)
    exclusions = {}
    states = {}
    for pair_id, foods in sorted(pairs.items()):
        try:
            latent = []
            public = []
            for food in foods:
                ingredients = sorted(by_food[food].items(),
                                     key=lambda item: (-item[1], int(item[0])))
                keys = tuple(code for code, _ in ingredients)
                total = sum(weight for _, weight in ingredients)
                selected = select_share_rank(keys, intervals)
                share = ingredients[selected.rank - 1][1] / total
                disclosure = make_starting_share_disclosure(
                    ingredient_count=len(keys), rank=selected.rank, latent_share=share,
                    regime=StartingShareRegime.PLUS_MINUS_1PP,
                )
                public.append(Stage26FoodState(food, keys, selected.rank, disclosure.interval))
                latent.append(share)
            pair_factors = {k: intervals[k] for food in public for k in food.factor_keys}
            state = Stage26PairState(*public, pair_factors, frozenset(), 2)
            if any(food.share_interval.is_point for food in public):
                exclusions[pair_id] = "degenerate share interval"
            elif state_value(state).certified:
                exclusions[pair_id] = "initial strict certificate before acquisition"
            else:
                actions = ordered_actions(state)
                states[pair_id] = state, actions
        except (KeyError, ValueError, ArithmeticError) as error:
            exclusions[pair_id] = f"infeasible input: {error}"
    return states, exclusions, len(pairs)


def ordered_actions(state):
    return tuple(sorted(available_actions(state),
                        key=lambda a: (a.kind is ActionKind.FACTOR, a.action_id)))


def share_atoms(state):
    atoms = {}
    for side, food in ((FoodSide.A, state.food_a), (FoodSide.B, state.food_b)):
        lower, upper = food.share_interval.lower, food.share_interval.upper
        atoms[side] = tuple((float(lower + (upper - lower) * fraction), .5)
                            for fraction in (Decimal(".25"), Decimal(".75")))
    return atoms


def code_receipt():
    paths = [Path(__file__), Path(__file__).with_name("two_query_reference.py")]
    paths += sorted((ROOT / "src/food_carbon_cert").rglob("*.py"))
    return {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in paths}


def register(output):
    states, exclusions, population = eligible_states()
    def count_factors(pair_id):
        return sum(action.kind is ActionKind.FACTOR for action in states[pair_id][1])
    ordered = sorted(states, key=lambda i: (count_factors(i), i))
    chosen = []
    for stratum, group in enumerate(np.array_split(ordered, 3), 1):
        for pair_id in sorted(map(int, group))[:2]:
            state, actions = states[pair_id]
            chosen.append({
                "pair_id": pair_id, "stratum": stratum, "stratum_size": len(group),
                "factor_action_count": count_factors(pair_id),
                "food_ids": [state.food_a.recipe_id, state.food_b.recipe_id],
                "ranks": [state.food_a.selected_rank, state.food_b.selected_rank],
                "share_intervals": [[str(f.share_interval.lower), str(f.share_interval.upper)]
                                    for f in (state.food_a, state.food_b)],
                "share_atoms": share_atoms(state),
                "action_ids": [action.action_id for action in actions],
            })
    if len(chosen) != 6:
        raise AssertionError("expected exactly six preselected eligible FCID states")
    dump(output, {
        "parent_git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_sha256": code_receipt(),
        "inputs_sha256": {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in INPUTS},
        "population": population, "eligible": len(ordered), "exclusions": exclusions,
        "design": {
            "factors": "archived DF_SD1, clipped below at zero", "starting_regime": "±1 pp",
            "shares": "independent equal-weight quarter and three-quarter atoms",
            "factors_prior": "independent continuous uniform, shared by commodity key",
            "factor_grids": [9, 9], "enclosure_cells_per_axis": 64, "margin": MARGIN,
            "ties": "share before factor, then canonical action identifier",
            "strata": "split eligible pairs in thirds ordered by factor count and stable ID; choose the lowest two IDs within each third",
        }, "selected": chosen,
    })


def independent_bounds(state):
    """Direct ordered-share LPs and explicit shared-factor corner enumeration."""
    a, b = state.food_a, state.food_b
    shared = set(a.factor_keys) & set(b.factor_keys)
    keys = sorted(shared)
    intervals = state.factor_intervals
    endpoints = [tuple(dict.fromkeys((intervals[k].lower, intervals[k].upper))) for k in keys]
    low, high = float("inf"), -float("inf")

    def optimize(food, corner, maximize):
        n = len(food.factor_keys)
        inequality = np.zeros((n - 1, n))
        for i in range(n - 1):
            inequality[i, i], inequality[i, i + 1] = -1., 1.
        bounds = [(0., 1.)] * n
        bounds[food.selected_rank - 1] = (float(food.share_interval.lower),
                                          float(food.share_interval.upper))
        scores = np.array([corner[k] if k in corner else
                           (intervals[k].upper if maximize else intervals[k].lower)
                           for k in food.factor_keys])
        sign = -1 if maximize else 1
        result = linprog(sign * scores, A_ub=inequality, b_ub=np.zeros(n - 1),
                         A_eq=[np.ones(n)], b_eq=[1.], bounds=bounds, method="highs")
        if not result.success:
            raise ValueError(f"independent LP failed with status {result.status}")
        return sign * float(result.fun)

    count = 0
    for values in product(*endpoints):
        corner = dict(zip(keys, values))
        low = min(low, optimize(a, corner, False) - optimize(b, corner, True))
        high = max(high, optimize(a, corner, True) - optimize(b, corner, False))
        count += 1
    return low, high, count


def verify_sign(reference, observations):
    state = reference.state
    coordinates = []
    for action, value in observations:
        if action.kind is ActionKind.FACTOR:
            interval = state.factor_intervals[action.acquisition.factor_key]
            coordinates.append(value)
            value = interval.lower + value * (interval.upper - interval.lower)
        state = apply_observation(state, action.acquisition, value)
    lower, upper, corners = independent_bounds(state)
    expected = (upper < -reference.margin, lower > reference.margin)
    actual = tuple(region.includes(coordinates)
                   for region in reference.event_for(*observations).directions)
    if expected != actual:
        raise AssertionError(f"LP/reference directions disagree: {expected}, {actual}")
    return corners


def fixture():
    state = Stage26PairState(
        Stage26FoodState("A", ("X", "Y"), 1, ShareInterval(.5, 1)),
        Stage26FoodState("B", ("B",), 1, ShareInterval.point(1)),
        {"X": FactorInterval(2, 4), "Y": FactorInterval(1, 7), "B": FactorInterval(3, 3)},
        frozenset(), 2,
    )
    reference = Reference(state, ordered_actions(state), {FoodSide.A: ((.5, .5), (1., .5))},
                          margin=0)
    scores = {action.action_id: reference.score(action) for action in reference.actions}
    for action, expected in zip(reference.actions, (5/6, 5/8, 7/12), strict=True):
        result = scores[action.action_id]
        if abs(result["reference"] - expected) > TOLERANCE:
            raise AssertionError((action.action_id, expected, result))
        if not result["cell_lower"] <= expected <= result["cell_upper"]:
            raise AssertionError((action.action_id, "fixture outside cell bounds", result))
    return scores


def audit(output, registration):
    started = perf_counter()
    registry = json.loads(registration.read_text(encoding="utf-8"))
    if {name: sha256_file(ROOT / name) for name in registry["inputs_sha256"]} != registry["inputs_sha256"]:
        raise ValueError("registered inputs changed")
    if code_receipt() != registry["code_sha256"]:
        raise ValueError("registered code changed")
    fixture_scores = fixture()
    states, _, _ = eligible_states()
    results = []
    for item in registry["selected"]:
        state, actions = states[item["pair_id"]]
        if [action.action_id for action in actions] != item["action_ids"]:
            raise ValueError("registered actions changed")
        reference = Reference(state, actions, share_atoms(state))
        corners = verify_sign(reference, ())
        sign_count = 1
        scores = []
        for action in actions:
            probes = [(.5, 1)] if action.kind is ActionKind.FACTOR else reference.law(action)
            for value, _ in probes:
                corners += verify_sign(reference, ((action, value),))
                sign_count += 1
            row = {"action_id": action.action_id, **reference.score(action)}
            row["grid_lower"] = max(0., row["grid"] - row["grid_radius"])
            row["grid_upper"] = min(1., row["grid"] + row["grid_radius"])
            if not row["cell_lower"] - TOLERANCE <= row["reference"] <= row["cell_upper"] + TOLERANCE:
                raise AssertionError(f"independent enclosure disagreement: {row}")
            if not row["grid_lower"] - TOLERANCE <= row["reference"] <= row["grid_upper"] + TOLERANCE:
                raise AssertionError(f"grid-bound disagreement: {row}")
            scores.append(row)
        polygon_checks = 0
        for first, second in combinations(
            [a for a in actions if a.kind is ActionKind.FACTOR], 2
        ):
            event = reference.event_for((first, None), (second, None))
            integral, _ = integrate_max(lambda x: [event.mass((x,))], event.breakpoints())
            if abs(integral - sum(area(region.polygon) for region in event.directions)) > TOLERANCE:
                raise AssertionError("fixed-pair polygon area and slice integral disagree")
            polygon_checks += 1
        best = max(row["reference"] for row in scores)
        exact_ties = [row["action_id"] for row in scores
                      if best - row["reference"] <= TOLERANCE]
        grid_best = max(row["grid"] for row in scores)
        grid_ties = [row["action_id"] for row in scores
                     if grid_best - row["grid"] <= TOLERANCE]
        grid_winner = next(row for row in scores if row["action_id"] == grid_ties[0])
        results.append({
            "pair_id": item["pair_id"], "scores": scores,
            "exact_best_set": exact_ties, "grid_best_set": grid_ties,
            "exact_first": exact_ties[0], "grid_first": grid_ties[0],
            "grid_changes_selected_action": exact_ties[0] != grid_ties[0],
            "grid_excludes_all_exact_optima": grid_ties[0] not in exact_ties,
            "first_action_loss": max(0., best - grid_winner["reference"]),
            "full_grid_policy_loss": max(0., best - grid_winner["grid_policy_value"]),
            "grid_choice_proved_unique": all(
                grid_winner["grid_lower"] > row["grid_upper"] for row in scores
                if row is not grid_winner),
            "independent_lp_sign_checks": sign_count, "shared_corners_enumerated": corners,
            "polygon_slice_checks": polygon_checks,
        })
        print(f"FCID pair {item['pair_id']}: {len(scores)} first-action scores checked", flush=True)
    dump(output, {"registration_sha256": sha256_file(registration),
                  "runtime_seconds": perf_counter() - started,
                  "worked_fixture": fixture_scores, "pairs": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("register", "audit"))
    parser.add_argument("registration", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "register":
        register(args.registration)
    elif args.output is None:
        parser.error("--output required for audit")
    else:
        audit(args.output, args.registration)
