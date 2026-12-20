import sqlite3
from contextlib import closing

import pytest

from ai_act_copilot.audit_log import connect, log_turn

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
