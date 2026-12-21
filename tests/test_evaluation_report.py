import json

import pytest

from ai_act_copilot.evaluation import agent_evaluation, evaluation_report, retrieval_evaluation
from ai_act_copilot.evaluation.agent_evaluation import all_conversations

SEARCH = {"in_scope": [{"id": "q01", "half": "check", "question": "?", "rank": 1, "best": 2.0}]}


def result(conversation, start, answer="It applies.", missed=False):
    """A saved score with its turns, in which every check passes unless the facts are missed."""
    quotes = [fact["quote"] for fact in conversation["key_facts"]]
    turn = {"time": start, "model": "test/model", "answer": answer}
    return {
        "id": conversation["id"],
        "half": conversation["half"],
        "declined": conversation["decline"],
        "right_outcome": bool(answer),
        "cites_expected": True if conversation["expected"] else None,
        "fitting_tool": True if conversation["tools"] else None,
        "key_facts_found": [] if missed else quotes,
        "key_facts_missed": quotes if missed else [],
        "tools": [],
        "removed": [],
        "tokens": 1000,
        "seconds": 2.0,
        "turns": [turn | {"question": message} for message in conversation["messages"]],
    }


@pytest.fixture
def saved(monkeypatch, tmp_path):
    """Save a perfect agent run and a model alone that missed every fact; return the folder."""
    questions = all_conversations()
    alone = [
        result(c, "2026-01-01T10:00:00", "" if c["id"] == "h07" else "Yes.", missed=True)
        for c in questions
    ]
    refused = next(score for score in alone if score["id"] == "a10")  # not about the Act's text
    refused.update(declined=True, right_outcome=False)
    credit = next(score for score in alone if score["id"] == "a08")
    credit["turns"][0]["answer"] = "It rates the creditworthiness of natural persons."
    runs = {
        (agent_evaluation, "RESULTS"): [result(c, "2026-01-02T10:00:00") for c in questions],
        (agent_evaluation, "BARE_RESULTS"): alone,
        (retrieval_evaluation, "RESULTS"): SEARCH,
    }
    for number, ((module, name), rows) in enumerate(runs.items()):
        path = tmp_path / f"{number}.json"
        path.write_text(json.dumps(rows), encoding="utf-8")
        monkeypatch.setattr(module, name, path)
    monkeypatch.setattr(evaluation_report, "REVIEW", tmp_path / "review.json")
    return tmp_path


def review(folder, agent_run="2026-01-02T10:00:00"):
    """Write a review that marks h03 as wrong."""
    text = {
        "agent_run": agent_run,
        "alone_run": "2026-01-01T10:00:00",
        "labels": {
            "agent": {"a06": "Wrong on the law", "h03": "Wrong on the law"},
            "alone": {"h07": "Wrong on the law"},
        },
        "findings": {
            "agent": {
                "h03": {"finding": "Scope & date.", "mistake": "Wrong law", "severity": "Major"},
                "a09": {"finding": "Short.", "mistake": "Gap", "severity": "Moderate"},
            }
        },
        "next_steps": [["Read Article 2", "h03"]],
        "limits": [["One run", "A direction only."]],
    }
    (folder / "review.json").write_text(json.dumps(text), encoding="utf-8")


def test_report_takes_its_numbers_from_the_saved_runs_in_both_formats(saved):
    review(saved)

    text, pdf = evaluation_report.write_report(saved / "out")

    report = text.read_text(encoding="utf-8")
    assert "| Right outcome | 31 of 31 ¹ | 30 of 31 |" in report  # h07 already counts as wrong
    assert (
        "¹ Counted by code. The review (section 4) marks some of these as failures: h03"
        " for the agent. Of the brief's questions, below: a06 for the agent." in report
    )
    assert "| The brief's | Agent | 10 of 10 ¹ |" in report
    assert "|  | Model alone | 9 of 10 ² |" in report and "² a10 counts as wrong only" in report
    assert "| Fitting tool | 26 of 26 | – |" in report
    assert "| Tokens in total | 31,000 | 31,000 |" in report
    assert "| Key facts word for word | 37 of 37 | 0 of 37 |" in report
    assert "| sample_questions.json | 10 |" in report
    assert (
        "| h07 | Bias data rule changed? | Right | 1 of 1 | **Wrong on the law** | 0 of 1 |"
        in report
    )
    assert "| h03 | Machinery with an AI component | **Wrong on the law** |" in report
    headings = [line for line in report.splitlines() if line.startswith("## ")]
    assert [heading[3:5] for heading in headings] == ["1.", "2.", "3.", "4.", "Ap"]
    assert pdf.read_bytes().startswith(b"%PDF")


def test_report_says_what_went_wrong_and_how_severe_it_is(saved):
    review(saved)

    report = evaluation_report.write_report(saved)[0].read_text(encoding="utf-8")

    assert "| a09 | Agent | All passed. | Short. | Gap | Moderate |" in report
    assert "| a10 | Agent | All passed. | – | – | – |" in report
    assert "|  | Model alone | Refused to answer. | – | – | Not graded |" in report
    assert "| h03 | Agent | All passed. | Scope & date. | Wrong law | Major |" in report
    missed = "“creditworthiness of natural persons”, “profiling of natural persons”"
    assert f"|  | Model alone | Not word for word: {missed}. | – | – |" in report
    assert "In a08 the missed quote is in an earlier answer" in report
    counts = [line for line in report.splitlines() if line.startswith("| **")]
    assert [line.split(" | ")[2] for line in counts] == ["0 of 10", "1 of 10", "0 of 10", "0 of 10"]


def test_every_finding_of_the_written_review_has_a_mistake_and_a_known_severity():
    written = json.loads(evaluation_report.REVIEW.read_text(encoding="utf-8"))

    for found in written["findings"].values():
        for finding in found.values():
            assert finding["finding"] and finding["mistake"]
            assert finding["severity"] in evaluation_report.SEVERITIES


def test_a_review_of_another_run_is_left_out(saved):
    review(saved, agent_run="2025-12-31T10:00:00")

    report = evaluation_report.write_report(saved)[0].read_text(encoding="utf-8")

    assert "Wrong on the law" not in report and "Scope & date." not in report
    assert "| Right outcome | 31 of 31 | 30 of 31 |" in report and "¹" not in report
    assert "| h07 | Bias data rule changed? | Right | 1 of 1 | **Empty** | 0 of 1 |" in report
    assert "Nobody has written a review" in report


def test_no_report_without_both_runs_or_after_the_questions_changed(saved, monkeypatch):
    monkeypatch.setattr(evaluation_report.agent_evaluation, "all_conversations", list)
    with pytest.raises(RuntimeError, match="questions changed"):
        evaluation_report.write_report(saved)

    agent_evaluation.BARE_RESULTS.unlink()
    with pytest.raises(RuntimeError, match="first run ai-act eval --bare$"):
        evaluation_report.write_report(saved)
