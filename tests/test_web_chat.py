import asyncio
import contextlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from starlette.testclient import TestClient

from ai_act_copilot.config import NOTICE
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

    @contextlib.asynccontextmanager
    async def fake_open_agent(chat, server):
        yield "agent"

    class FakeConversation:
        def __init__(self, agent):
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
            return TURN

    monkeypatch.setattr(web_chat, "open_agent", fake_open_agent)
    monkeypatch.setattr(web_chat, "Conversation", FakeConversation)
    with TestClient(web_chat.make_app(chat="client")) as client:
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
