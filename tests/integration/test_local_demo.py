"""Regression checks for the runnable certification workflow."""

from copy import deepcopy

import pytest

from app.service import MODEL_MODES, SAMPLE, Session, read_case, replay


@pytest.mark.skipif("learned" not in MODEL_MODES, reason="Local disclosure model export is unavailable")
def test_learned_demo_uses_model_and_certifies():
    case = read_case(SAMPLE)
    flat = replay(case, "uniform")
    learned = replay(case, "learned")
    assert learned[0]["lower_half_weights"][0] == pytest.approx(.6277048525)
    assert flat[0]["next_query"] != learned[0]["next_query"]
    assert learned[-1]["decision"] == "A_LOWER"
    assert flat[-1]["decision"] == "ABSTAIN"
    assert flat[-1]["spent"] == learned[-1]["spent"] == 2
    for prior in ("uniform", "learned"):
        ref, fast = (replay(case, prior, method) for method in ("exact", "screened"))
        assert len(ref) == len(fast)
        fields = ("decision", "difference_bounds", "next_query", "spent", "observations")
        assert [[r[k] for k in fields] for r in ref] == [[r[k] for k in fields] for r in fast]


def test_rejected_observation_keeps_session_intact():
    session = Session(read_case(SAMPLE))
    initial = session.snapshot()
    for query, bad in [(initial["next_query"], "NaN"), (initial["next_query"], 100), ("made-up", 2)]:
        with pytest.raises(ValueError):
            session.observe(query, bad)
        assert session.snapshot() == initial
    trace = read_case(SAMPLE)["demo_observations"]
    while query := session.snapshot()["next_query"]:
        session.observe(query, trace[query])
    finished = session.snapshot()
    with pytest.raises(ValueError):
        session.observe(initial["next_query"], 2.2)
    assert session.snapshot() == finished


def test_initial_certificate_needs_no_query():
    case = deepcopy(read_case(SAMPLE))
    case["factors"]["oats"] = [1, 1.5]
    case["factors"]["apple"] = [1, 1.5]
    result = Session(case).snapshot()
    assert result["decision"] == "A_LOWER"
    assert result["spent"] == 0
    assert result["next_query"] is None


def test_rejects_infeasible_initial_rank():
    case = read_case(SAMPLE)
    case["food_a"]["share_interval"] = [.1, .2]
    with pytest.raises(ValueError, match="ordered rank domain"):
        Session(case)
