import asyncio
import json
from contextlib import closing

import pytest
from agent_framework import BaseChatClient, ChatResponse, Message
from mcp import Client

from ai_act_copilot.audit_log import connect
from ai_act_copilot.config import VERSIONS
from ai_act_copilot.evaluation.agent_evaluation import (
    HARD_QUESTIONS,
    SAMPLE_QUESTIONS,
    all_conversations,
    bare_agent,
    hold_bare,
    load_conversations,
    run,
    save,
    score,
    summarise,
    wrong_key_facts,
)
from ai_act_copilot.mcp_server.copilot_server import server
from ai_act_copilot.rag import citations
from ai_act_copilot.rag.answer import DECLINE
from ai_act_copilot.rag.citations import UNIT_NAME

CREDIT = {
    "id": "a08",
    "half": "tune",
    "messages": ["Classify: credit limits.", "What if a human reviews it?"],
    "decline": False,
    "expected": ["Annex III", "Article 6"],
    "tools": ["classify_use_case"],
    "key_facts": [
        {
            "quote": "creditworthiness of natural persons",
            "in": "Annex III",
            "version": "consolidated",
        },
        {"quote": "EUR 15 000 000", "in": "Article 99", "version": "consolidated"},
    ],
}
TAX = {
    "id": "a09",
    "half": "tune",
    "messages": ["Tax?"],
    "decline": True,
    "expected": [],
    "tools": [],
    "key_facts": [],
}


def turn(answer, sources=(), tools=(), removed=(), tokens=100, seconds=1.0):
    return {
        "answer": answer,
        "sources": [{"citation": citation} for citation in sources],
        "tool_calls": [{"tool": tool} for tool in tools],
        "removed_citations": list(removed),
        "tokens": {"total_token_count": tokens},
        "seconds": seconds,
    }


def listed_tools():
    """The names of the tools the MCP server lists."""

    async def listed():
        async with Client(server) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    return asyncio.run(listed())


def well_formed(conversations, tools):
    """Check ids, messages, tools and expected units; a decline expects no article."""
    assert len({c["id"] for c in conversations}) == len(conversations)
    for c in conversations:
        assert c["messages"] and set(c["tools"]) <= tools
        assert all(UNIT_NAME.fullmatch(name) for name in c["expected"])
        assert not (c["decline"] and c["expected"])
        assert not (c["decline"] and c["key_facts"])
        for fact in c["key_facts"]:  # short, so an answer can quote it word for word
            assert len(fact["quote"].split()) <= 8 and fact["version"] in VERSIONS
            assert UNIT_NAME.match(fact["in"])


def test_question_set_meets_the_brief_and_names_only_real_tools():
    brief = load_conversations(SAMPLE_QUESTIONS)
    ours = load_conversations()

    assert len(brief) == 10 and {c["half"] for c in brief} == {"tune"}
    assert {c["half"] for c in ours} == {"check"}
    assert len(ours) >= 15 and sum(c["decline"] for c in ours) >= 3
    well_formed(brief + ours, listed_tools())


def test_hard_set_is_its_own_check_set():
    hard = load_conversations(HARD_QUESTIONS)

    assert {c["half"] for c in hard} == {"hard"}
    ids = [c["id"] for c in all_conversations()]
    assert len(ids) == len(set(ids)) and all(c["title"] for c in all_conversations())
    well_formed(hard, listed_tools())


def test_last_answer_is_scored_on_outcome_sources_and_tools():
    turns = [
        turn("High-risk.", ["Annex III, point 5(b)"], ["classify_use_case"], tokens=900),
        turn("Still high-risk.", ["Article 6(3)"], [], ["Article 14(9), consolidated"], 400),
    ]

    result = score(CREDIT, turns)

    assert result["right_outcome"] and not result["declined"]
    assert result["cites_expected"] is True and result["fitting_tool"] is True
    assert result["tools"] == ["classify_use_case"]
    assert result["removed"] == ["Article 14(9), consolidated"]
    assert result["tokens"] == 1300 and result["seconds"] == 2.0
    assert result["key_facts_found"] == [] and len(result["key_facts_missed"]) == 2


def test_key_facts_count_only_when_the_answer_quotes_them_word_for_word():
    answer = (
        "It evaluates the Creditworthiness of natural  persons [Annex III, consolidated];"
        " the fine is up to EUR 15 million [Article 99, consolidated]."
    )

    result = score(CREDIT, [turn(answer)])

    assert result["key_facts_found"] == ["creditworthiness of natural persons"]
    assert result["key_facts_missed"] == ["EUR 15 000 000"]


def test_a_key_fact_in_a_provision_the_answer_shows_word_for_word_counts():
    source = {
        "citation": "Annex III, point 5",
        "version": "consolidated",
        "text": "(b) evaluate the creditworthiness of natural persons",
    }
    answered = turn("Here is the point:\n{{Annex III, point 5, consolidated}}")

    result = score(CREDIT, [answered | {"sources": [source]}])

    assert "creditworthiness of natural persons" in result["key_facts_found"]


def test_a_key_fact_inside_a_citation_tag_does_not_count():
    fact = {"quote": "Annex III", "in": "Annex III", "version": "consolidated"}

    result = score(CREDIT | {"key_facts": [fact]}, [turn("High-risk [Annex III, consolidated].")])

    assert result["key_facts_found"] == []


def test_key_facts_must_be_word_for_word_in_the_provision_they_name():
    act = {
        ("Annex III", "consolidated"): {
            "text": "(b) evaluate the creditworthiness of\nnatural persons"
        },
        ("Article 99", "consolidated"): {"text": "up to EUR 15\u00a0000\u00a0000 or"},
    }
    wrong_fact = {"quote": "EUR 35 000 000", "in": "Article 99", "version": "consolidated"}
    missing = {"quote": "EUR 15 000 000", "in": "Article 99", "version": "original"}
    conversations = [CREDIT, CREDIT | {"id": "x", "key_facts": [wrong_fact, missing]}]

    wrong = wrong_key_facts(conversations, lambda citation, version: act.get((citation, version)))

    assert wrong == [
        'x: "EUR 35 000 000" is not in Article 99, consolidated',
        'x: "EUR 15 000 000" is not in Article 99, original',
    ]


def test_decline_is_right_only_when_expected():
    assert score(TAX, [turn(DECLINE)])["right_outcome"] is True
    assert score(TAX, [turn("About 35%.")])["right_outcome"] is False
    assert score(CREDIT, [turn(DECLINE)])["right_outcome"] is False
    assert score(TAX, [turn(DECLINE)])["cites_expected"] is None


def test_an_empty_answer_is_never_the_right_outcome():
    assert score(CREDIT, [turn("")])["right_outcome"] is False
    assert score(TAX, [turn("")])["right_outcome"] is False


def test_answer_citing_another_article_does_not_count():
    result = score(CREDIT, [turn("High-risk.", ["Article 26(1)"], ["search_ai_act"])])

    assert result["cites_expected"] is False and result["fitting_tool"] is False


def test_summary_counts_each_half_and_only_checks_that_apply():
    results = [
        score(CREDIT, [turn("High-risk.", ["Annex III, point 5(b)"], ["classify_use_case"])]),
        score(TAX, [turn(DECLINE)]),
        score(CREDIT | {"half": "check"}, [turn(DECLINE)]),
    ]

    summary = summarise(results)

    assert summary["tune"] == {
        "conversations": 2,
        "right outcome": 2,
        "cites expected": 1,
        "of expected": 1,
        "fitting tool": 1,
        "of tools": 1,
        "key facts": 0,
        "of key facts": 2,
        "removed citations": 0,
        "tool calls": 1,
        "tokens": 200,
        "seconds": 2.0,
    }
    assert summary["check"]["right outcome"] == 0


def test_saved_results_keep_each_score_with_its_turns(tmp_path):
    path = tmp_path / "eval" / "results.json"
    turns = [[turn(DECLINE)]]

    save([score(TAX, turns[0])], turns, path)

    [row] = json.loads(path.read_text())
    assert row["id"] == "a09" and row["turns"][0]["answer"] == DECLINE


class ScriptedModel(BaseChatClient):
    """A stand-in chat model with no tools: gives its replies in order."""

    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)

    async def _reply(self):
        return ChatResponse(messages=Message("assistant", [self.replies.pop(0)]))

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        return self._reply()


@pytest.fixture
def act(monkeypatch):
    """Stand in for the index: the Act holds only Annex III, point 5 in the consolidated text."""
    unit = {"citation": "Annex III, point 5", "text": "5. Access to services: (b) credit."}
    found = {("Annex III, point 5(b)", "consolidated"): unit}
    monkeypatch.setattr(
        citations, "lookup", lambda citation, version: found.get((citation, version))
    )


def test_bare_model_is_scored_by_the_same_rules_with_its_citations_looked_up(act):
    model = ScriptedModel(
        "High-risk [Annex III, point 5(b), consolidated] [Article 52(1), consolidated].",
        "Still high-risk.",
        DECLINE,
    )
    shown = []

    results, turns = asyncio.run(
        run(bare_agent(model), [CREDIT, TAX], shown.append, talk=hold_bare)
    )

    credit, tax = results
    assert shown == results
    assert turns[0][0]["removed_citations"] == ["Article 52(1), consolidated"]
    assert [source["citation"] for source in turns[0][0]["sources"]] == ["Annex III, point 5"]
    assert credit["tools"] == [] and credit["fitting_tool"] is False
    assert credit["cites_expected"] is False  # the second, last answer cites nothing
    assert credit["removed"] == ["Article 52(1), consolidated"]
    assert tax["right_outcome"] is True


def test_bare_model_brackets_listing_several_citations_are_read_one_by_one(act):
    model = ScriptedModel(
        "High-risk [Annex III, point 5(b), consolidated; Article 52(1), consolidated].",
        "Still high-risk.",
    )

    _, turns = asyncio.run(run(bare_agent(model), [CREDIT], talk=hold_bare))

    first = turns[0][0]
    assert [source["citation"] for source in first["sources"]] == ["Annex III, point 5"]
    assert first["removed_citations"] == ["Article 52(1), consolidated"]


def test_bare_model_turns_are_written_to_the_audit_log(act):
    model = ScriptedModel("High-risk [Annex III, point 5(b), consolidated].", "Still.", DECLINE)

    asyncio.run(run(bare_agent(model), [CREDIT, TAX], talk=hold_bare))

    with closing(connect()) as db:
        rows = db.execute("SELECT question, answer FROM turns ORDER BY id").fetchall()
    assert rows == [
        ("Classify: credit limits.", "High-risk [Annex III, point 5(b), consolidated]."),
        ("What if a human reviews it?", "Still."),
        ("Tax?", DECLINE),
    ]
