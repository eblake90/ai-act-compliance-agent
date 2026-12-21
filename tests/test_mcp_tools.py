import asyncio
import json
from contextlib import closing

import pytest
from mcp import Client

from ai_act_copilot.audit_log import connect
from ai_act_copilot.config import NOTICE
from ai_act_copilot.mcp_server import classify_use_case as classify
from ai_act_copilot.mcp_server import get_article as article_tool
from ai_act_copilot.mcp_server import search_ai_act as search_tool
from ai_act_copilot.mcp_server import table_of_contents as contents_module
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
    assert set(tools) == {
        "search_ai_act",
        "get_article",
        "classify_use_case",
        "list_obligations",
        "compare_versions",
        "application_timeline",
        "search_research_papers",
    }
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


def test_a_number_without_a_unit_type_searches_an_article_or_an_annex(searched):
    call("search_ai_act", query="definitions", number="3")
    call("search_ai_act", query="high-risk areas", number="III")

    assert [(unit_type, number) for *_, unit_type, number in searched] == [
        ("article", "3"),
        ("annex", "III"),
    ]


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
        return found and found | {
            "title": "T",
            "amendment": "",
            "located_in": "",
            "text": "1. …",
            "source_url": "u",
        }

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
    """Stand in for lookup: the five deciding provisions exist."""
    if label not in classify.DECIDING:
        return None
    return {
        "citation": label,
        "version": version,
        "title": f"Title of {label}",
        "amendment": "",
        "located_in": "",
        "text": "…",
        "source_url": "u",
    }


def test_classification_gives_the_agent_the_deciding_provisions(monkeypatch):
    monkeypatch.setattr(classify, "lookup", fake_provision)

    result = call(
        "classify_use_case", use_case_description="Rank CVs of job applicants.", sector="hiring"
    )

    data = result.structured_content
    assert [p["citation"] for p in data["provisions"]] == list(classify.DECIDING)
    assert {p["version"] for p in data["provisions"]} == {"consolidated"}
    assert data["use_case"] == "Rank CVs of job applicants.\nSector: hiring"
    assert data["categories"][-1] == "unclear"
    assert data["notice"] == classify.NOTICE


def test_a_missing_deciding_provision_is_an_error(monkeypatch):
    monkeypatch.setattr(
        classify, "lookup", lambda label, version: None if label == "Annex I" else {}
    )

    result = call("classify_use_case", use_case_description="Rank CVs of job applicants.")

    assert result.is_error
    assert "ai-act ingest" in result.content[0].text


def test_every_tool_call_is_logged_with_client_inputs_and_output(searched):
    call("search_ai_act", query="social scoring")
    call("get_article")

    with closing(connect()) as db:
        rows = db.execute("SELECT client, tool, arguments, output, failed FROM mcp_calls")
        search, article = rows.fetchall()
    assert search[:2] == ("mcp", "search_ai_act")
    assert json.loads(search[2]) == {"query": "social scoring"}
    assert "Article 5(1)" in search[3] and search[4] == 0
    assert article[1] == "get_article" and "Give article_number" in article[3] and article[4] == 1


class Stored:
    """A stand-in for the index that holds the metadata of two chunks."""

    def get(self, where, include):
        article = {"unit_type": "article", "number": "1", "title": "Subject matter"}
        article |= {"chapter": "I", "chapter_title": "General provisions", "section": ""}
        annex = {"unit_type": "annex", "number": "III", "title": "High-risk AI systems - 4."}
        return {"metadatas": [article | {"section_title": ""}, annex]}


def test_the_table_of_contents_is_read_as_a_resource_and_logged(monkeypatch):
    monkeypatch.setattr(contents_module, "default_collection", Stored)

    async def run():
        async with Client(server) as client:
            return await client.read_resource("ai-act://contents/consolidated")

    [content] = asyncio.run(run()).contents
    outline = json.loads(content.text)
    assert outline["chapters"][0]["sections"][0]["articles"] == [
        {"number": "1", "title": "Subject matter"}
    ]
    assert outline["annexes"] == [{"number": "III", "title": "High-risk AI systems"}]
    with closing(connect()) as db:
        [row] = db.execute("SELECT tool, arguments, failed FROM mcp_calls").fetchall()
    assert row == ("resources/read", '{"uri": "ai-act://contents/consolidated"}', 0)


def test_the_assessment_prompt_names_the_role_the_tools_and_the_notice():
    async def run():
        async with Client(server) as client:
            listed = (await client.list_prompts()).prompts
            filled = await client.get_prompt(
                "compliance_assessment",
                {"use_case_description": "Ranks CVs of job applicants.", "role": "deployer"},
            )
            return listed, filled

    listed, filled = asyncio.run(run())
    [prompt] = listed
    assert [(a.name, a.required) for a in prompt.arguments] == [
        ("use_case_description", True),
        ("role", True),
        ("sector", False),
    ]
    text = filled.messages[0].content.text
    assert "We are the deployer." in text and "Ranks CVs of job applicants." in text
    assert 'list_obligations for the role "deployer"' in text
    assert text.endswith(NOTICE)
    with closing(connect()) as db:
        [row] = db.execute("SELECT tool, failed FROM mcp_calls").fetchall()
    assert row == ("prompts/get", 0)
