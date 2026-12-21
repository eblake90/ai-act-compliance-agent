import asyncio
import json

from mcp import Client

from ai_act_copilot.evaluation.agent_evaluation import load_conversations, save, score, summarise
from ai_act_copilot.mcp_server.copilot_server import server
from ai_act_copilot.rag.answer import DECLINE
from ai_act_copilot.rag.citations import UNIT_NAME

CREDIT = {
    "id": "a08",
    "half": "tune",
    "messages": ["Classify: credit limits.", "What if a human reviews it?"],
    "decline": False,
    "expected": ["Annex III", "Article 6"],
    "tools": ["classify_use_case"],
}
TAX = {
    "id": "a09",
    "half": "tune",
    "messages": ["Tax?"],
    "decline": True,
    "expected": [],
    "tools": [],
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


def test_question_set_meets_the_brief_and_names_only_real_tools():
    conversations = load_conversations()

    async def listed():
        async with Client(server) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    tools = asyncio.run(listed())
    assert len(conversations) >= 15
    assert sum(c["decline"] for c in conversations) >= 3
    assert len({c["id"] for c in conversations}) == len(conversations)
    assert {c["half"] for c in conversations} == {"tune", "check"}
    for c in conversations:
        assert c["messages"] and set(c["tools"]) <= tools
        assert all(UNIT_NAME.fullmatch(name) for name in c["expected"])
        assert not (c["decline"] and c["expected"])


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


def test_decline_is_right_only_when_expected():
    assert score(TAX, [turn(DECLINE)])["right_outcome"] is True
    assert score(TAX, [turn("About 35%.")])["right_outcome"] is False
    assert score(CREDIT, [turn(DECLINE)])["right_outcome"] is False
    assert score(TAX, [turn(DECLINE)])["cites_expected"] is None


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
