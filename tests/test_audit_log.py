import sqlite3
from contextlib import closing

import pytest

from ai_act_copilot.audit_log import connect, log_turn, log_web_chat, session_turns, web_chats

TURN = {
    "time": "2026-12-20T08:00:00+00:00",
    "session": "s1",
    "model": "m",
    "question": "Is social scoring banned?",
    "answer": "Yes [Article 5(1), consolidated].",
    "tokens": {"input_token_count": 10},
    "seconds": 1.5,
    "tool_calls": [
        {
            "tool": "search_ai_act",
            "arguments": {"query": "social scoring"},
            "output": "Article 5(1) ...",
            "failed": False,
            "seconds": 0.4,
        }
    ],
}


def test_turn_and_its_tool_calls_are_written_together():
    turn_id = log_turn(TURN)

    with closing(connect()) as db:
        question, tokens = db.execute("SELECT question, tokens FROM turns").fetchone()
        calls = db.execute("SELECT turn_id, position, tool, arguments FROM agent_tool_calls")
        assert calls.fetchall() == [(turn_id, 1, "search_ai_act", '{"query": "social scoring"}')]
    assert question == TURN["question"] and tokens == '{"input_token_count": 10}'


def test_failed_turn_is_logged_with_its_error():
    log_turn({k: v for k, v in TURN.items() if k != "answer"} | {"error": "TimeoutError: slow"})

    with closing(connect()) as db:
        assert db.execute("SELECT answer, error FROM turns").fetchone() == (
            None,
            "TimeoutError: slow",
        )


@pytest.mark.parametrize("change", ["UPDATE turns SET answer = 'edited'", "DELETE FROM turns"])
def test_rows_cannot_be_changed_or_deleted(change):
    log_turn(TURN)

    with closing(connect()) as db, pytest.raises(sqlite3.DatabaseError, match="append-only"):
        db.execute(change)


def test_web_chats_are_listed_newest_first_and_noted_once():
    log_web_chat("s1", "2026-12-20T08:00:00+00:00", "Is social scoring banned?")
    log_web_chat("s2", "2026-12-20T09:00:00+00:00", "Chatbot duties?")
    log_web_chat("s1", "2026-12-20T10:00:00+00:00", "a second first message")
    log_turn(TURN | {"session": "terminal-chat"})  # a terminal chat or an evaluation run

    assert web_chats() == [
        {"id": "s2", "time": "2026-12-20T09:00:00+00:00", "title": "Chatbot duties?"},
        {"id": "s1", "time": "2026-12-20T08:00:00+00:00", "title": "Is social scoring banned?"},
    ]


def test_session_turns_come_back_in_order_with_their_tool_calls():
    log_turn(TURN | {"sources": [{"citation": "Article 5(1)"}], "removed_citations": []})
    log_turn({k: v for k, v in TURN.items() if k != "answer"} | {"error": "TimeoutError: slow"})
    log_turn(TURN | {"session": "other"})

    first, failed = session_turns("s1")

    assert first["question"] == TURN["question"] and first["answer"] == TURN["answer"]
    assert first["sources"] == [{"citation": "Article 5(1)"}]
    assert first["tool_calls"] == TURN["tool_calls"]
    assert failed["answer"] is None and failed["error"] == "TimeoutError: slow"
    assert session_turns("unknown") == []
