"""Reproduce the scope boundary between input decimals and normalized proofs."""

from fractions import Fraction
import json

from app.ranking_evidence import _proof_problem, evidence_state, verify_evidence
from food_carbon_cert.certification.ranking_proof import build_proof


def main():
    a_factor, a_other, b_factor = "999999.99999999994", "1000000", "999999.99999999995"
    supplied_gap = (Fraction(a_factor) + Fraction(a_other)) / 2 - Fraction(b_factor)
    payload = {
        "input": {
            "food_a": {"name": "A", "category": "demo", "ingredients": ["a", "other"],
                       "selected_rank": 2, "share_interval": ["0.5", "0.5"]},
            "food_b": {"name": "B", "category": "demo", "ingredients": ["b"],
                       "selected_rank": 1, "share_interval": ["1", "1"]},
            "factors": {"a": [a_factor, a_factor], "other": [a_other, a_other], "b": [b_factor, b_factor]},
        },
        "result": {"decision": "A_LOWER", "observations": [], "spent": 0, "budget": 2,
                   "foods": ["A", "B"], "next_query": None},
    }
    problem = _proof_problem(evidence_state(payload), "A_LOWER")
    margin = Fraction("1e-12")
    tree = build_proof(*problem, margin)
    payload["ranking_proof"] = {"version": 1, "status": "attached", "decision": "A_LOWER",
                                "margin": str(margin), "tree": tree}
    checked = verify_evidence(payload)
    bound = Fraction(checked["upper_bound_winner_minus_loser"])
    assert supplied_gap == Fraction(1, 50_000_000_000)
    assert checked["status"] == "verified" and bound == Fraction(-1, 20_000_000_000)
    print(json.dumps({"exact_input_gap": str(supplied_gap), "normalized_proof": checked}, indent=2))


if __name__ == "__main__":
    main()
