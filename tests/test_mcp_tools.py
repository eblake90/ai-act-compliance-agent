import asyncio

import pytest
from mcp import Client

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


def test_search_tool_is_listed_with_a_description_and_typed_schemas():
    async def run():
        async with Client(server) as client:
            return (await client.list_tools()).tools

    [tool] = [tool for tool in asyncio.run(run()) if tool.name == "search_ai_act"]
    assert tool.description.startswith("Search the EU AI Act")
    assert tool.input_schema["required"] == ["query"]
    assert tool.input_schema["properties"]["top_k"]["maximum"] == 10
    assert "results" in tool.output_schema["properties"]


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
