"""Versioned ranking proofs for saved application evidence."""

from fractions import Fraction

from food_carbon_cert.certification import DEFAULT_ENGINEERING_TOLERANCE
from food_carbon_cert.certification.ranking_proof import ProofFood, build_proof, check_proof, rational
from food_carbon_cert.stage26 import FactorAcquisition, FoodSide, ShareAcquisition, apply_observation

from .service import configuration, number


PROOF_VERSION = 1
MINIMUM_MARGIN = Fraction(str(DEFAULT_ENGINEERING_TOLERANCE))
CERTIFIED_DIRECTIONS = {"A_LOWER", "B_LOWER"}


def _proof_problem(state, decision):
    foods = tuple(ProofFood(food.factor_keys, food.selected_rank,
                            (Fraction(food.share_interval.lower), Fraction(food.share_interval.upper)))
                  for food in (state.food_a, state.food_b))
    if decision == "B_LOWER":
        foods = foods[::-1]
    boxes = {key: (Fraction(str(box.lower)), Fraction(str(box.upper))) for key, box in state.factor_intervals.items()}
    return (*foods, boxes)


def ranking_evidence(state, certificate):
    """Generate an additional proof for a claimed ranking without changing it."""
    decision = certificate.decision.value
    if decision not in CERTIFIED_DIRECTIONS:
        return {"version": PROOF_VERSION, "status": "not_applicable"}
    margin = max(MINIMUM_MARGIN, Fraction(str(certificate.tolerance)))
    try:
        problem = _proof_problem(state, decision)
        tree = build_proof(*problem, margin)
        if tree is not None:
            check_proof(*problem, margin, tree)
            return {"version": PROOF_VERSION, "status": "attached", "decision": decision,
                    "margin": str(margin), "tree": tree}
    except ValueError:
        # The existing result remains available when its exact proof cannot be checked.
        pass
    return {"version": PROOF_VERSION, "status": "unavailable"}


def evidence_state(payload):
    """Reconstruct the declared terminal state without scoring any query or rank."""
    if not isinstance(payload, dict) or not isinstance(result := payload.get("result"), dict):
        raise ValueError("Expected an application evidence object with a result")
    state, _ = configuration(payload.get("input"))
    initial_foods = [state.food_a.recipe_id, state.food_b.recipe_id]
    observations = result.get("observations")
    if (not isinstance(observations, list) or len(observations) > state.budget or
            type(result.get("spent")) is not int or result["spent"] != len(observations) or
            result.get("budget") != state.budget or result.get("foods") != initial_foods):
        raise ValueError("Evidence foods, observations or budget do not match the input")
    for row in observations:
        if not isinstance(row, dict) or not isinstance(query := row.get("query"), str):
            raise ValueError("Malformed evidence observation")
        answer = number(row.get("answer"), "Evidence observation")
        if query.startswith("factor:"):
            key = query.removeprefix("factor:")
            bounds = state.factor_intervals.get(key)
            if bounds is None or bounds.lower == bounds.upper:
                raise ValueError("Evidence factor is outside the available acquisitions")
            acquisition = FactorAcquisition(key)
        else:
            acquisition = None
            for side, food in ((FoodSide.A, state.food_a), (FoodSide.B, state.food_b)):
                if query == f"share:{side.value}:{food.selected_rank}" and not food.share_interval.is_point:
                    acquisition = ShareAcquisition(side)
                    break
            if acquisition is None:
                raise ValueError("Evidence share is outside the available acquisitions")
        state = apply_observation(state, acquisition, answer)
    return state


def verify_evidence(payload):
    """Verify the saved mathematical proof for the declared inputs and observations."""
    state = evidence_state(payload)
    result = payload["result"]
    decision = result.get("decision")
    if not isinstance(decision, str) or decision not in CERTIFIED_DIRECTIONS | {"ABSTAIN"}:
        raise ValueError("Unknown evidence decision")
    if "ranking_proof" not in payload:
        return {"status": "legacy", "decision": decision}
    proof = payload["ranking_proof"]
    if not isinstance(proof, dict) or type(proof.get("version")) is not int or proof["version"] != PROOF_VERSION:
        raise ValueError("Unsupported ranking proof version")
    expected_status = "unavailable" if decision in CERTIFIED_DIRECTIONS else "not_applicable"
    if proof.get("status") == expected_status and set(proof) == {"version", "status"}:
        return {"status": expected_status, "decision": decision}
    if (proof.get("status") != "attached" or set(proof) != {"version", "status", "decision", "margin", "tree"}
            or proof.get("decision") != decision or decision not in CERTIFIED_DIRECTIONS or result.get("next_query") is not None):
        raise ValueError("Proof must match the terminal ranking in the evidence")
    margin = rational(proof["margin"])
    if margin < MINIMUM_MARGIN:
        raise ValueError("Ranking proof margin is below the minimum")
    upper, nodes = check_proof(*_proof_problem(state, decision), margin, proof["tree"])
    return {"status": "verified", "decision": decision, "upper_bound_winner_minus_loser": str(upper),
            "margin": str(margin), "nodes": nodes}
