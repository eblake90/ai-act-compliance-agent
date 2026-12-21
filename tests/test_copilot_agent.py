import asyncio
import json
from contextlib import closing

import pytest
from agent_framework import BaseChatClient, ChatResponse, Content, FunctionInvocationLayer, Message
from mcp import Client

from ai_act_copilot.agent import copilot_agent
from ai_act_copilot.agent.copilot_agent import Conversation, open_agent
from ai_act_copilot.audit_log import connect
from ai_act_copilot.mcp_server import search_ai_act as search_tool
from ai_act_copilot.mcp_server.copilot_server import server
from ai_act_copilot.rag import citations

HIT = {
    "citation": "Article 5(1)",
    "version": "consolidated",
    "title": "Prohibited AI practices",
    "amendment": "",
    "text": "1. The following AI practices shall be prohibited: (c) social scoring.",
    "matched": ["Article 5(1), point (c)"],
    "score": 4.2,
    "source_url": "u",
}


class ScriptedChat(FunctionInvocationLayer, BaseChatClient):
    """A stand-in chat model: gives its replies in order and keeps what it was sent."""

    def __init__(self, *replies):
        super().__init__()
        self.replies = list(replies)  # a (tool, arguments[, note]) tuple asks for a tool call
        self.calls = []  # per model call: the messages and the names of the tools offered

    async def _reply(self, messages, options):
        self.calls.append((list(messages), [tool.name for tool in options.get("tools") or []]))
        reply = self.replies.pop(0)
        if isinstance(reply, tuple):  # a tool call, with any note the model writes beside it
            tool, arguments, *note = reply
            call = Content.from_function_call(f"call-{len(self.calls)}", tool, arguments=arguments)
            return ChatResponse(messages=Message("assistant", [*note, call]))
        return ChatResponse(messages=Message("assistant", [reply]))

    def _inner_get_response(self, *, messages, stream, options, **kwargs):
        return self._reply(messages, options)


def converse(chat, *questions):
    """Hold one conversation with the agent on the in-memory server; return its replies."""

    async def run():
        async with Client(server) as client, open_agent(chat, client) as agent:
            conversation = Conversation(agent)
            return [await conversation.ask(question) for question in questions]

    return asyncio.run(run())


def tool_results(messages):
    """The text of every tool result among the messages the model was sent."""
    return [
        str(content.result)
        for message in messages
        for content in message.contents
        if content.type == "function_result"
    ]


@pytest.fixture(autouse=True)
def act(monkeypatch):
    """Stand in for the index: the Act holds only HIT, in the consolidated version."""
    found = {(HIT["citation"], HIT["version"]): HIT}
    monkeypatch.setattr(
        citations, "lookup", lambda citation, version: found.get((citation, version))
    )


@pytest.fixture
def searched(monkeypatch):
    monkeypatch.setattr(search_tool, "search", lambda *args: [HIT])
    monkeypatch.setattr(search_tool, "expand_pieces", lambda hits: hits)


def test_agent_is_offered_every_tool_the_server_lists():
    chat = ScriptedChat("Hello.")
    converse(chat, "Hi")

    async def listed():
        async with Client(server) as client:
            return {tool.name for tool in (await client.list_tools()).tools}

    assert set(chat.calls[0][1]) == asyncio.run(listed())


def test_tool_result_reaches_the_model_before_it_answers(searched):
    chat = ScriptedChat(
        ("search_ai_act", {"query": "social scoring"}),
        "Social scoring is prohibited [Article 5(1), consolidated].",
    )

    [turn] = converse(chat, "Is social scoring banned?")

    assert turn["answer"] == "Social scoring is prohibited [Article 5(1), consolidated]."
    [result] = tool_results(chat.calls[1][0])
    assert "Article 5(1)" in result and "social scoring" in result


def test_notes_written_beside_tool_calls_stay_out_of_the_answer(searched):
    chat = ScriptedChat(
        ("search_ai_act", {"query": "social scoring"}, "Let me search for that."),
        "Social scoring is prohibited [Article 5(1), consolidated].",
    )

    [turn] = converse(chat, "Is social scoring banned?")

    assert turn["answer"] == "Social scoring is prohibited [Article 5(1), consolidated]."


def test_tool_error_text_reaches_the_model():
    chat = ScriptedChat(
        ("get_article", {"article_number": "6", "annex_number": "III"}),
        "Let me read them one at a time.",
    )

    converse(chat, "Show Article 6 and Annex III")

    [result] = tool_results(chat.calls[1][0])
    assert "Give article_number or annex_number" in result


def test_follow_up_sees_the_earlier_turn():
    chat = ScriptedChat("It recommends credit limits.", "Then the deployer duties apply.")

    converse(chat, "Our AI recommends credit limits.", "And if we are only the deployer?")

    follow_up = " ".join(message.text for message in chat.calls[1][0])
    assert "recommends credit limits" in follow_up and "only the deployer" in follow_up


def test_reopened_conversation_goes_on_from_its_earlier_turns(searched):
    chat = ScriptedChat("As said, it is banned [Article 5(1), consolidated].")
    earlier = [
        {
            "question": "Is social scoring banned?",
            "answer": "Yes [Article 5(1), consolidated].",
            "tool_calls": [
                {
                    "tool": "search_ai_act",
                    "arguments": {"query": "social scoring"},
                    "output": json.dumps({"results": [HIT]}),
                    "failed": False,
                    "seconds": 0.4,
                }
            ],
        },
        {"question": "And fines?", "answer": None, "tool_calls": []},
    ]

    async def run():
        async with Client(server) as client, open_agent(chat, client) as agent:
            talk = Conversation(agent, session_id="chat-1", earlier=earlier)
            return await talk.ask("Remind me why?")

    turn = asyncio.run(run())

    sent = [message.text for message in chat.calls[0][0]]
    assert "Is social scoring banned?" in sent and "Yes [Article 5(1), consolidated]." in sent
    assert "And fines?" not in sent  # a failed turn has no answer to remember
    assert turn["session"] == "chat-1" and turn["tool_calls"] == []
    assert turn["removed_citations"] == []  # an earlier turn's tool showed Article 5


def test_tool_calls_are_capped_and_errors_passed_on_in_full():
    chat = ScriptedChat()

    async def enter():
        async with Client(server) as client, open_agent(chat, client):
            pass

    asyncio.run(enter())

    settings = chat.function_invocation_configuration
    assert settings["max_function_calls"] == 10
    assert settings["include_detailed_errors"] is True


def test_missing_key_stops_before_the_server_starts(monkeypatch):
    monkeypatch.setattr(copilot_agent, "LLM_API_KEY", "")

    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        copilot_agent.chat_client()


def test_each_tool_call_is_traced_and_logged_with_inputs_output_and_latency(searched):
    chat = ScriptedChat(
        ("search_ai_act", {"query": "social scoring"}),
        ("get_article", {"article_number": "6", "annex_number": "III"}),
        "Done.",
    )

    [turn] = converse(chat, "Is social scoring banned?")

    search, article = turn["tool_calls"]
    assert search["tool"] == "search_ai_act" and search["arguments"] == {"query": "social scoring"}
    assert "Article 5(1)" in search["output"] and search["failed"] is False
    assert article["failed"] is True and "Give article_number" in article["output"]
    assert all(call["seconds"] >= 0 for call in turn["tool_calls"])
    with closing(connect()) as db:
        assert db.execute("SELECT question, answer FROM turns").fetchall() == [
            ("Is social scoring banned?", "Done.")
        ]
        logged = db.execute("SELECT tool, failed FROM agent_tool_calls ORDER BY position")
        assert logged.fetchall() == [("search_ai_act", 0), ("get_article", 1)]


def test_each_turn_keeps_only_its_own_tool_calls(searched):
    chat = ScriptedChat(("search_ai_act", {"query": "social scoring"}), "Yes.", "No tools needed.")

    first, second = converse(chat, "Is social scoring banned?", "Thanks")

    assert len(first["tool_calls"]) == 1 and second["tool_calls"] == []


def test_answer_keeps_only_citations_the_tools_showed_and_the_act_holds(searched):
    chat = ScriptedChat(
        ("search_ai_act", {"query": "social scoring"}),
        "Banned [Article 5(1), consolidated], see also [Article 99(1), consolidated].",
    )

    [turn] = converse(chat, "Is social scoring banned?")

    assert turn["answer"] == "Banned [Article 5(1), consolidated], see also."
    assert [source["citation"] for source in turn["sources"]] == ["Article 5(1)"]
    assert turn["removed_citations"] == ["Article 99(1), consolidated"]
    with closing(connect()) as db:
        [(removed,)] = db.execute("SELECT removed_citations FROM turns").fetchall()
    assert removed == '["Article 99(1), consolidated"]'


def test_quotes_the_tools_or_the_user_did_not_say_lose_their_marks_and_are_logged(searched):
    chat = ScriptedChat(
        ("search_ai_act", {"query": "social scoring"}),
        'Yes: "AI practices shall be prohibited", so "scoring is always prohibited".',
        'You asked "is social scoring banned", and "AI practices shall be prohibited".',
    )

    first, second = converse(chat, "Is social scoring banned?", "Remind me why?")

    assert first["answer"] == (
        'Yes: "AI practices shall be prohibited", so scoring is always prohibited.'
    )
    assert first["unquoted"] == ["scoring is always prohibited"]
    assert second["answer"].count('"') == 4 and second["unquoted"] == []
    with closing(connect()) as db:
        rows = db.execute("SELECT turn_id, words FROM unquoted").fetchall()
    assert rows == [(1, "scoring is always prohibited")]


def test_follow_up_may_cite_what_an_earlier_turn_showed(searched):
    chat = ScriptedChat(
        ("search_ai_act", {"query": "social scoring"}),
        "Yes [Article 5(1), consolidated].",
        "As said, [Article 5(1), consolidated].",
    )

    _, second = converse(chat, "Is social scoring banned?", "Remind me why?")

    assert second["removed_citations"] == [] and second["tool_calls"] == []
    assert second["answer"] == "As said, [Article 5(1), consolidated]."


def test_model_that_runs_out_of_tool_calls_is_asked_to_answer_from_what_it_has(searched):
    calls = [("search_ai_act", {"query": f"social scoring {n}"}) for n in range(11)]
    chat = ScriptedChat(*calls, "Banned [Article 5(1), consolidated].")

    [turn] = converse(chat, "Is social scoring banned?")

    assert turn["answer"] == "Banned [Article 5(1), consolidated]."
    assert len(turn["tool_calls"]) == 10
    assert "used all your tool calls" in chat.calls[-1][0][-1].text


def test_tools_stay_off_while_it_answers_and_the_turn_fails_without_an_answer(searched):
    calls = [("search_ai_act", {"query": f"social scoring {n}"}) for n in range(22)]
    chat = ScriptedChat(*calls)

    no_answer = pytest.RaisesExc(RuntimeError, match="no answer within the tool-call limit")
    with pytest.RaisesGroup(no_answer, flatten_subgroups=True):  # the MCP client wraps it
        converse(chat, "Is social scoring banned?")

    with closing(connect()) as db:
        [(answer, error)] = db.execute("SELECT answer, error FROM turns").fetchall()
        outputs = [row[0] for row in db.execute("SELECT output FROM agent_tool_calls")]
    assert answer is None and "tool-call limit" in error
    assert len(outputs) == 20 and all(output.startswith("Not run") for output in outputs[10:])
