"""Validated inputs and one auditable two-query session."""

from dataclasses import asdict, dataclass
from copy import deepcopy
from math import isfinite
from pathlib import Path
import json

import numpy as np

from benchmark_exact_stopping import TIE, bench
from benchmark_matched_stopping import select
from fcid_coverage_confirmation import conditional_value, normalized_observation
from food_carbon_cert.certification import Decision
from food_carbon_cert.disclosure import ShareInterval
from food_carbon_cert.stage26 import (
    FoodSide, ShareAcquisition, Stage26FoodState, Stage26PairState, apply_observation,
    certify_stage26_state,
)
from food_carbon_cert.stage26.preflight import exact_rank_feasible_interval
from food_carbon_cert.uncertainty import FactorInterval
from matched_scoring_benchmark import ordered_actions, share_law
from two_query_reference import Reference


SAMPLE = Path(__file__).with_name("assets") / "example.json"
MODEL_MODES = ("uniform",)
if SAMPLE.with_name("disclosure_model.py").is_file():
    MODEL_MODES += ("learned",)
SCORERS = {"screened": "strip_screen", "exact": "exact"}


def number(value, field):
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        raise ValueError(f"{field} must be a finite number")
    try:
        converted = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{field} must be a finite number") from None
    if not isfinite(converted):
        raise ValueError(f"{field} must be a finite number")
    return converted


def text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value.strip()


def interval(values, field):
    if not isinstance(values, list) or len(values) != 2:
        raise ValueError(f"{field} requires two endpoints")
    lo, hi = [number(v, field) for v in values]
    if lo > hi:
        raise ValueError(f"{field} lower endpoint exceeds its upper endpoint")
    return lo, hi


def food(row, field):
    if not isinstance(row, dict):
        raise ValueError(f"{field} must be an object")
    name = text(row.get("name"), f"{field}.name")
    category = text(row.get("category", "unknown"), f"{field}.category")
    ingredients = row.get("ingredients")
    if not isinstance(ingredients, list) or not 1 <= len(ingredients) <= 24:
        raise ValueError(f"{field}.ingredients must contain 1 to 24 ordered commodity keys")
    keys = tuple(text(key, f"{field}.ingredients") for key in ingredients)
    rank = row.get("selected_rank")
    if type(rank) is not int or not 1 <= rank <= len(keys):
        raise ValueError(f"{field}.selected_rank is out of range")
    bounds = ShareInterval(*interval(row.get("share_interval"), f"{field}.share_interval"))
    lo, hi = exact_rank_feasible_interval(len(keys), rank)
    # Decimal conversion of a supplied floating endpoint can reach a rational
    # rank limit within one unit of floating-point resolution.
    if float(bounds.lower) < float(lo) or float(bounds.upper) > float(hi):
        raise ValueError(f"{field}.share_interval lies outside the ordered rank domain")
    def snap(value):
        if float(value) == float(lo):
            return lo
        if float(value) == float(hi):
            return hi
        return value

    bounds = ShareInterval(snap(bounds.lower), snap(bounds.upper))
    return Stage26FoodState(name, keys, rank, bounds), category


def read_case(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def configuration(record):
    if not isinstance(record, dict):
        raise ValueError("The input must be a JSON object")
    a, cat_a = food(record.get("food_a"), "food_a")
    b, cat_b = food(record.get("food_b"), "food_b")
    if a.recipe_id == b.recipe_id:
        raise ValueError("Food names must be distinct")
    provided = record.get("factors")
    if not isinstance(provided, dict):
        raise ValueError("factors must map commodity keys to intervals")
    keys = sorted(set(a.factor_keys) | set(b.factor_keys))
    if set(provided) != set(keys):
        raise ValueError("Provide exactly one shared factor interval for every commodity in the recipes")
    factors = {key: FactorInterval(*interval(provided[key], f"factor {key}")) for key in keys}
    if any(box.lower < 0 or box.upper > 1e6 for box in factors.values()):
        raise ValueError("Factor bounds must lie between 0 and 1,000,000")
    return Stage26PairState(a, b, factors, frozenset(), 2), (cat_a, cat_b)


def learned_weights(state, categories):
    from .assets.disclosure_model import apply_catboost_model
    from scipy.special import ndtr

    result = []
    scale, uniform_weight = .22, .15
    for food_state, category in zip((state.food_a, state.food_b), categories, strict=True):
        n, rank = len(food_state.factor_keys), food_state.selected_rank
        lo, hi = map(float, exact_rank_feasible_interval(n, rank))
        if food_state.share_interval.is_point:
            result.append(.5)
            continue
        center = float(np.clip(apply_catboost_model([n, rank, lo, hi, hi - lo],
                               [category, food_state.factor_keys[rank - 1],
                                food_state.factor_keys[0]]), 0, 1))
        left, right = [float(np.clip((float(x) - lo) / (hi - lo), 0, 1))
                       for x in (food_state.share_interval.lower, food_state.share_interval.upper)]
        if left == right:
            result.append(.5)
            continue
        norm = ndtr((1 - center) / scale) - ndtr(-center / scale)

        def cdf(value):
            return (1 - uniform_weight) * (ndtr((value - center) / scale)
                    - ndtr(-center / scale)) / norm + uniform_weight * value

        probability = cdf(right) - cdf(left)
        result.append(.5 if probability <= 1e-15 else float(np.clip(
            (cdf((left + right) / 2) - cdf(left)) / probability, 0, 1)))
    return result


@dataclass(frozen=True)
class Evidence:
    query: str
    answer: float


class Session:
    def __init__(self, record, prior="uniform", scorer="screened"):
        if prior not in MODEL_MODES or scorer not in SCORERS:
            raise ValueError("Unsupported prior or scorer")
        self.initial, categories = configuration(record)
        self.input_record = deepcopy({key: value for key, value in record.items() if key != "demo_observations"})
        self.state = self.initial
        self.prior, self.scorer = prior, scorer
        self.history = []
        self.work = {"integrated": 0, "constant": 0, "pruned": 0}
        self.weights = [.5, .5] if prior == "uniform" else learned_weights(self.state, categories)
        atoms = share_law(self.state, .5)
        for side, weight in zip((FoodSide.A, FoodSide.B), self.weights, strict=True):
            low, high = atoms[side]
            atoms[side] = ((low[0], weight), (high[0], 1 - weight))
        actions = ordered_actions(self.initial)
        self.reference = Reference(self.initial, actions, atoms)
        self.certificate = certify_stage26_state(self.state)
        self.first = self.next_action = None
        self.reason = None
        self._recommend()

    def _recommend(self, observed=None):
        self.next_action = None
        if self.certificate.decision is not Decision.ABSTAIN:
            self.reason = "The entire emissions interval supports the same ranking."
            return
        if not self.state.remaining_budget:
            self.reason = "The two-query budget is exhausted and the bounds do not support a strict ranking."
            return
        if not self.history:
            if self.reference.actions:
                self.first, self.work = select(self.reference, SCORERS[self.scorer])
                self.next_action = self.first
        else:
            actions = ordered_actions(self.state)
            coordinate = normalized_observation(self.initial, self.first, observed)
            scores = [conditional_value(self.reference, self.first, coordinate, a) for a in actions]
            if scores and max(scores) > TIE:
                self.next_action = actions[bench.first_best(scores)]
        self.reason = ("Record the exact observation for the recommended query."
                       if self.next_action else
                       "The bounds do not support a strict ranking. No eligible query has positive modeled certification value.")

    def observe(self, query, value):
        if self.next_action is None or query != self.next_action.action_id:
            raise ValueError("The observation must answer the current recommended query")
        observed = number(value, "Observation")
        updated = apply_observation(self.state, self.next_action.acquisition, observed)
        certificate = certify_stage26_state(updated)
        self.state, self.certificate = updated, certificate
        self.history.append(Evidence(query, observed))
        self._recommend(observed)
        return self.snapshot()

    def export_evidence(self):
        from .ranking_evidence import ranking_evidence

        return {"input": deepcopy(self.input_record), "result": self.snapshot(),
                "ranking_proof": ranking_evidence(self.state, self.certificate)}

    def snapshot(self):
        query = None
        if self.next_action:
            acquisition = self.next_action.acquisition
            if isinstance(acquisition, ShareAcquisition):
                food = self.state.food_a if acquisition.side == FoodSide.A else self.state.food_b
                bounds = food.share_interval
                query = {"prompt": f"Exact share at rank {food.selected_rank} for {food.recipe_id}",
                         "unit": "fraction of ingredient mass"}
            else:
                bounds = self.state.factor_intervals[acquisition.factor_key]
                query = {"prompt": f"Exact emissions factor for {acquisition.factor_key}",
                         "unit": "kg CO₂e per kg ingredient"}
            query["interval"] = [float(bounds.lower), float(bounds.upper)]
        return {
            "foods": [self.initial.food_a.recipe_id, self.initial.food_b.recipe_id],
            "decision": self.certificate.decision.value,
            "difference_bounds": [self.certificate.lower_bound, self.certificate.upper_bound],
            "reason": self.reason, "spent": self.state.spent, "budget": self.state.budget,
            "next_query": self.next_action.action_id if self.next_action else None,
            "query_details": query,
            "prior": self.prior, "scorer": self.scorer, "lower_half_weights": self.weights,
            "first_query_work": self.work, "observations": [asdict(entry) for entry in self.history],
        }


def replay(record, prior="uniform", scorer="screened", *, evidence=False):
    session = Session(record, prior, scorer)
    sample = record.get("demo_observations", {})
    if not isinstance(sample, dict):
        raise ValueError("demo_observations must be an object")
    trace = [session.snapshot()]
    while session.next_action and session.next_action.action_id in sample:
        query = session.next_action.action_id
        trace.append(session.observe(query, sample[query]))
    return session.export_evidence() if evidence else trace
