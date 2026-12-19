import asyncio
import json

import pytest
from mcp import Client

from ai_act_copilot.mcp_server import classify_use_case as classify
from ai_act_copilot.mcp_server import get_article as article_tool
from ai_act_copilot.mcp_server import search_ai_act as search_tool
from ai_act_copilot.mcp_server.copilot_server import server

HIT = {
    "citation": "Article 5(1)",
    "version": "consolidated",
    "title": "Prohibited AI practices",
    "amendment": "",
    "text": "1. The following AI practices shall be prohibited: (c) social scoring.",
    "matched": ["Article 5(1), point (c)"],
    "score": 4.2,
    "source_url": "u",
    "parent": "",
    "part": "",
    "footnotes": "",
}


def call(tool: str, **arguments):
    """Call one tool the way an agent does: through an MCP client connected to the server."""

    async def run():
        async with Client(server) as client:
            return await client.call_tool(tool, arguments)

    return asyncio.run(run())


@pytest.fixture
def searched(monkeypatch):
    """Stand in for the search and the piece expansion; record each search's arguments."""
    calls = []

    def fake_search(query, top_k, version, unit_type, number):
        calls.append((query, top_k, version, unit_type, number))
        if "tax" in query:
            return [HIT | {"score": -7.0}]
        return [HIT, HIT | {"citation": "Recital 28", "score": -9.5}]

    monkeypatch.setattr(search_tool, "search", fake_search)
    monkeypatch.setattr(search_tool, "expand_pieces", lambda hits: hits)
    return calls


def test_tools_are_listed_with_descriptions_and_typed_schemas():
    async def run():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    tools = {tool.name: tool for tool in asyncio.run(run())}
    assert set(tools) == {"search_ai_act", "get_article", "classify_use_case", "list_obligations"}
    assert all(tool.description and tool.output_schema for tool in tools.values())
    search = tools["search_ai_act"]
    assert search.input_schema["required"] == ["query"]
    assert search.input_schema["properties"]["top_k"]["maximum"] == 10
    assert tools["get_article"].input_schema["properties"]["version"]["default"] == "consolidated"


def test_search_returns_units_with_citation_version_and_link_and_drops_weak_ones(searched):
    result = call("search_ai_act", query="social scoring", version="consolidated", top_k=3)

    assert searched == [("social scoring", 3, "consolidated", None, None)]
    assert result.structured_content == {
        "results": [{key: HIT[key] for key in search_tool.Unit.__annotations__}],
        "note": "",
    }


def test_search_with_no_good_match_returns_nothing_and_says_so(searched):
    result = call("search_ai_act", query="corporate tax rate in Malta")

    assert result.structured_content == {"results": [], "note": search_tool.NO_MATCH}


def test_a_call_outside_the_schema_is_refused_before_it_searches(searched):
    result = call("search_ai_act", query="social scoring", top_k=50)

    assert result.is_error
    assert searched == []


STORED = {  # (label, version) -> what lookup returns
    ("Article 6", "consolidated"): {"citation": "Article 6", "version": "consolidated"},
    ("Annex III", "consolidated"): {"citation": "Annex III", "version": "consolidated"},
    ("Article 10", "original"): {"citation": "Article 10", "version": "original"},
}


@pytest.fixture
def looked_up(monkeypatch):
    """Stand in for the exact lookup with STORED; record each label and version asked for."""
    calls = []

    def fake_lookup(label, version):
        calls.append((label, version))
        found = STORED.get((label, version))
        return found and found | {"title": "T", "amendment": "", "text": "1. …", "source_url": "u"}

    monkeypatch.setattr(article_tool, "lookup", fake_lookup)
    return calls


def test_article_is_looked_up_by_its_number_in_the_consolidated_version(looked_up):
    result = call("get_article", article_number="6")

    assert looked_up == [("Article 6", "consolidated")]
    assert result.structured_content["citation"] == "Article 6"


def test_annex_number_in_digits_or_lower_case_finds_the_roman_numeral(looked_up):
    assert call("get_article", annex_number="3").structured_content["citation"] == "Annex III"
    assert call("get_article", annex_number="iii").structured_content["citation"] == "Annex III"


def test_a_number_only_in_the_other_version_says_where_it_is(looked_up):
    result = call("get_article", article_number="10")

    assert result.is_error
    assert "Article 10 is not in the consolidated version. It is in the original one." in (
        result.content[0].text
    )


def test_a_number_in_neither_version_is_reported_as_missing(looked_up):
    result = call("get_article", article_number="999")

    assert result.is_error
    assert "Article 999 is not in the EU AI Act." in result.content[0].text


@pytest.mark.parametrize(
    "arguments",
    [{}, {"article_number": "6", "annex_number": "III"}, {"article_number": "six"}],
)
def test_a_call_without_exactly_one_valid_number_is_refused(looked_up, arguments):
    assert call("get_article", **arguments).is_error
    assert looked_up == []


def fake_provision(label, version):
    """Stand in for lookup: the five deciding provisions and the points inside them exist."""
    unit = label.split("(")[0].split(",")[0]
    if unit not in classify.DECIDING:
        return None
    return {"citation": label, "title": f"Title of {unit}", "text": "…", "source_url": "u"}


@pytest.fixture
def model(monkeypatch):
    """Stand in for the chat model; set .reply to what it answers, read .messages it got."""

    class Model:
        def __init__(self):
            self.reply, self.messages = "", []

        def __call__(self, messages):
            self.messages = messages
            return self.reply

    fake = Model()
    monkeypatch.setattr(classify, "lookup", fake_provision)
    monkeypatch.setattr(classify, "default_llm", fake)
    return fake


def test_classification_keeps_only_provisions_that_exist_among_those_shown(model):
    model.reply = (
        "```json\n"
        + json.dumps(
            {
                "category": "high-risk",
                "confidence": "high",
                "provisions": ["Annex III, point 4", "Article 99", "Article 6(2)"],
                "reasoning": "It ranks job applicants.",
                "questions": ["Ignored unless unclear?"],
            }
        )
        + "\n```"
    )

    result = call("classify_use_case", use_case_description="Rank CVs of job applicants.")

    data = result.structured_content
    assert (data["category"], data["confidence"]) == ("high-risk", "high")
    assert [p["citation"] for p in data["supporting_provisions"]] == [
        "Annex III, point 4",
        "Article 6(2)",
    ]
    assert data["questions"] == []
    assert data["notice"] == classify.NOTICE
    shown = model.messages[1]["content"]
    assert all(f"[{name}]" in shown for name in classify.DECIDING)
    assert "Use case: Rank CVs of job applicants.\nSector: not stated" in shown


def test_a_category_with_no_real_provision_behind_it_gets_low_confidence(model):
    model.reply = json.dumps(
        {"category": "prohibited", "confidence": "high", "provisions": ["Article 999"]}
    )

    data = call("classify_use_case", use_case_description="Scores citizens' behaviour.")
    assert data.structured_content["confidence"] == "low"


def test_an_unclear_case_returns_the_questions_that_would_settle_it(model):
    questions = ["Does it rank job applicants?", "Does it decide promotions?", "A", "B", "C"]
    model.reply = json.dumps(
        {"category": "unclear", "confidence": "low", "provisions": [], "questions": questions}
    )

    data = call("classify_use_case", use_case_description="An AI tool that helps our HR team.")
    assert data.structured_content["category"] == "unclear"
    assert data.structured_content["questions"] == questions[:4]


@pytest.mark.parametrize("reply", ["I think it is high-risk.", '{"category": "risky"}'])
def test_a_reply_that_is_not_a_classification_is_an_error(model, reply):
    model.reply = reply

    assert call("classify_use_case", use_case_description="Rank CVs of job applicants.").is_error
