"""Evidence export, checking, and fallback at the application's normal entry points."""

from copy import deepcopy
from fractions import Fraction
import json
import sys
from types import SimpleNamespace

import pytest

from app.__main__ import main
from app.desktop import Desktop
from app.ranking_evidence import verify_evidence
from app.service import MODEL_MODES, SAMPLE, Session, read_case, replay


@pytest.fixture
def ranking_case():
    case = read_case(SAMPLE)
    case["demo_observations"]["share:A:1"] = .95
    return case


@pytest.fixture
def ranking_evidence(ranking_case):
    return replay(ranking_case, evidence=True)


def test_headless_proof_matches_existing_terminal_result(ranking_case, ranking_evidence):
    assert ranking_evidence["result"] == replay(ranking_case)[-1]
    assert "demo_observations" not in ranking_evidence["input"]
    check = verify_evidence(json.loads(json.dumps(ranking_evidence)))
    assert check["status"] == "verified"
    assert check["decision"] == "A_LOWER"
    assert Fraction(check["upper_bound_winner_minus_loser"]) == Fraction(-14, 25)


@pytest.mark.skipif("learned" not in MODEL_MODES, reason="Local disclosure model export is unavailable")
def test_learned_demo_proof():
    case = read_case(SAMPLE)
    evidence = replay(case, "learned", evidence=True)
    assert evidence["result"] == replay(case, "learned")[-1]
    check = verify_evidence(evidence)
    assert check["status"] == "verified"
    assert Fraction(check["upper_bound_winner_minus_loser"]) == Fraction(-4, 5)


def test_reverse_ranking_proof_saves_without_acquisition():
    case = read_case(SAMPLE)
    case["factors"] = {"oats": [6, 6], "apple": [6, 6], "rice": [3, 3]}
    session = Session(case)
    evidence = session.export_evidence()
    assert evidence["result"]["spent"] == 0
    assert verify_evidence(evidence)["decision"] == "B_LOWER"


def test_abstention_and_a_legacy_export():
    exported = replay(read_case(SAMPLE), evidence=True)
    assert verify_evidence(exported) == {"status": "not_applicable", "decision": "ABSTAIN"}
    del exported["ranking_proof"]
    assert verify_evidence(exported) == {"status": "legacy", "decision": "ABSTAIN"}


def test_unavailable_proof_does_not_replace_certificate(monkeypatch, ranking_case):
    monkeypatch.setattr("app.ranking_evidence.build_proof", lambda *args: None)
    evidence = replay(ranking_case, evidence=True)
    assert evidence["result"] == replay(ranking_case)[-1]
    assert verify_evidence(evidence) == {"status": "unavailable", "decision": "A_LOWER"}


@pytest.mark.parametrize("edit", ["direction", "missing_branch", "factor_input", "repeated_observation",
                                  "impossible_observation", "margin", "bad_coefficient", "bad_version"])
def test_verifier_rejects_changed_or_malformed_evidence(ranking_evidence, edit):
    evidence = deepcopy(ranking_evidence)
    proof = evidence["ranking_proof"]
    observations = evidence["result"]["observations"]
    if edit == "direction":
        proof["decision"] = "B_LOWER"
    elif edit == "missing_branch":
        proof["tree"] = {"split": "oats", "low": proof["tree"]}
    elif edit == "factor_input":
        evidence["input"]["factors"]["rice"] = [0, 0]
    elif edit == "repeated_observation":
        observations[1] = observations[0].copy()
    elif edit == "impossible_observation":
        observations[0]["answer"] = -1
    elif edit == "margin":
        proof["margin"] = "0"
    elif edit == "bad_coefficient":
        proof["tree"]["lines"][0][0] = "1e999999999"
    else:
        proof["version"] = True
    with pytest.raises(ValueError):
        verify_evidence(evidence)


def test_desktop_save_and_cli_verify(monkeypatch, tmp_path, capsys, ranking_case):
    session = Session(ranking_case)
    while session.next_action:
        query = session.next_action.action_id
        session.observe(query, ranking_case["demo_observations"][query])
    path = tmp_path / "evidence.json"
    monkeypatch.setattr("app.desktop.filedialog.asksaveasfilename", lambda **options: str(path))
    Desktop.save(SimpleNamespace(root=None, session=session))
    monkeypatch.setattr(sys, "argv", ["app", "--verify-evidence", str(path)])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"
