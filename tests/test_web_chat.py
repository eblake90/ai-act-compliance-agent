import asyncio
import contextlib
import json
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from starlette.testclient import TestClient

from ai_act_copilot.audit_log import log_turn, log_web_chat
from ai_act_copilot.config import NOTICE
from ai_act_copilot.evaluation import agent_evaluation
from ai_act_copilot.interface import web_chat

CALL = {"tool": "search_ai_act", "arguments": {"query": "chatbot"}, "seconds": 0.8, "failed": False}
TURN = {
    "answer": "Tell users [Article 50(1), consolidated].",
    "sources": [],
    "removed_citations": [],
}


@pytest.fixture
def app(monkeypatch):
    """Stand in for the agent and its conversations; record each message per conversation."""
    started = []
    other_chat_started = asyncio.Event()
    released = []  # "hold" answers once the test appends to this

    @contextlib.asynccontextmanager
    async def fake_open_agent(chat, server):
        yield "agent"

    class FakeConversation:
        def __init__(self, agent, *, session_id, earlier):
            self.session_id, self.earlier = session_id, earlier
            self.messages = []
            self.trace = type("Trace", (), {"on_call": None})()
            started.append(self)

        async def ask(self, message):
            if message == "break":
                raise TimeoutError("model did not answer")
            if message == "wait for the other chat":
                await asyncio.wait_for(other_chat_started.wait(), 2)
            if message == "other chat":
                other_chat_started.set()
            self.messages.append(message)
            self.trace.on_call(CALL)
            while message == "hold" and not released:
                await asyncio.sleep(0.01)
            return TURN

    monkeypatch.setattr(web_chat, "open_agent", fake_open_agent)
    monkeypatch.setattr(web_chat, "Conversation", FakeConversation)
    with TestClient(web_chat.make_app(chat="client")) as client:
        client.release = lambda: released.append(True)
        yield client, started


def events(response):
    return [json.loads(line) for line in response.text.splitlines()]


def test_page_shows_the_ai_notice(app):
    client, _ = app

    page = client.get("/")

    assert page.status_code == 200 and NOTICE in page.text and "{{NOTICE}}" not in page.text


def test_message_streams_each_tool_call_then_the_turn(app):
    client, _ = app

    response = client.post("/chat", json={"chat": "a", "message": "Chatbot duties?"})

    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert events(response) == [{"tool": CALL}, {"turn": TURN}]


def test_each_chat_keeps_its_own_conversation(app):
    client, started = app

    for chat, message in (("a", "first"), ("b", "other"), ("a", "follow-up")):
        client.post("/chat", json={"chat": chat, "message": message})

    assert [talk.messages for talk in started] == [["first", "follow-up"], ["other"]]


def test_failed_turn_sends_a_short_error_and_the_chat_goes_on(app):
    client, _ = app

    failed = client.post("/chat", json={"chat": "a", "message": "break"})
    after = client.post("/chat", json={"chat": "a", "message": "again"})

    assert events(failed) == [{"error": "That question failed (TimeoutError)."}]
    assert events(after)[-1] == {"turn": TURN}


def test_two_chats_answer_at_the_same_time(app):
    client, _ = app

    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(
            client.post, "/chat", json={"chat": "a", "message": "wait for the other chat"}
        )
        second = pool.submit(client.post, "/chat", json={"chat": "b", "message": "other chat"})

    assert events(first.result())[-1] == {"turn": TURN}
    assert events(second.result())[-1] == {"turn": TURN}


def test_first_message_lists_the_chat_under_its_start(app):
    client, _ = app

    client.post(
        "/chat", json={"chat": "a", "message": "  What does Article 50 require of chatbots?"}
    )

    [chat] = client.get("/chats").json()
    assert chat["id"] == "a" and chat["title"] == "What does Article 50 require of chatbots"


def test_saved_chat_reopens_with_its_turns_and_goes_on_after_a_restart(app):
    client, started = app
    log_web_chat("old", "2026-12-20T08:00:00+00:00", "Chatbot duties?")
    call = CALL | {"output": "x" * 5000}
    log_turn(
        {"time": "t", "session": "old", "question": "Chatbot duties?", "seconds": 1.0}
        | TURN
        | {"tool_calls": [call]}
    )

    [turn] = client.get("/chats/old").json()
    client.post("/chat", json={"chat": "old", "message": "And for deployers?"})

    assert turn["question"] == "Chatbot duties?" and turn["answer"] == TURN["answer"]
    assert turn["tool_calls"][0]["output"] == "x" * web_chat.SHOWN_OUTPUT
    [talk] = started
    assert talk.session_id == "old" and talk.messages == ["And for deployers?"]
    assert [earlier["question"] for earlier in talk.earlier] == ["Chatbot duties?"]
    assert len(talk.earlier[0]["tool_calls"][0]["output"]) == 5000  # the agent gets it whole


def test_chat_opened_while_answering_shows_its_question_and_calls_so_far(app):
    client, _ = app

    with ThreadPoolExecutor(1) as pool:
        answered = pool.submit(client.post, "/chat", json={"chat": "a", "message": "hold"})
        for _ in range(200):  # until the turn has started
            if (turns := client.get("/chats/a").json()) and turns[-1].get("tool_calls"):
                break
            time.sleep(0.01)
        [chat] = client.get("/chats").json()
        client.release()
        answered.result()
    after = client.get("/chats/a").json()

    assert chat["title"] == "hold"
    assert turns == [{"question": "hold", "answering": True, "tool_calls": [CALL | {"output": ""}]}]
    assert after == []  # the question is no longer pending (the fake logs no turn)


def test_saved_evaluation_runs_can_be_read_as_chats(app, monkeypatch, tmp_path):
    client, started = app
    turn = TURN | {"question": "Chatbots?", "tool_calls": [CALL | {"output": "x" * 5000}]}
    saved = [{"id": "c01", "right_outcome": False, "turns": [turn]}]
    (tmp_path / "agent.json").write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(agent_evaluation, "RESULTS", tmp_path / "agent.json")
    monkeypatch.setattr(agent_evaluation, "BARE_RESULTS", tmp_path / "none.json")

    listed = client.get("/evaluation").json()
    chat = client.get("/evaluation/agent/c01").json()

    assert listed == {
        "agent": [{"id": "c01", "title": "c01 Chatbots?", "right": False}],
        "alone": [],
    }
    assert chat["score"] == {"id": "c01", "right_outcome": False}
    assert chat["turns"][0]["answer"] == TURN["answer"]
    assert len(chat["turns"][0]["tool_calls"][0]["output"]) == web_chat.SHOWN_OUTPUT
    assert client.get("/evaluation/alone/c01").status_code == 404
    assert client.get("/evaluation/other/c01").status_code == 404
    assert started == []  # reading a run never reaches the agent
