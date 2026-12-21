"""The audit log: every chat turn and every MCP tool call, kept in one SQLite database.

The web chat reads its chats back from it too, so they outlast a refresh or a restart.
"""

import json
import sqlite3
from contextlib import closing

from ai_act_copilot.config import AUDIT_DB

# Each table's columns. JSON columns hold the arguments, token counts and lists as text.
TABLES = {
    "turns": """
        id INTEGER PRIMARY KEY,
        time TEXT NOT NULL,
        session TEXT NOT NULL,
        model TEXT,
        question TEXT NOT NULL,
        answer TEXT,
        error TEXT,
        sources TEXT,
        removed_citations TEXT,
        tokens TEXT,
        seconds REAL NOT NULL""",
    "agent_tool_calls": """
        turn_id INTEGER NOT NULL REFERENCES turns (id),
        position INTEGER NOT NULL,
        tool TEXT NOT NULL,
        arguments TEXT NOT NULL,
        output TEXT NOT NULL,
        failed INTEGER NOT NULL,
        seconds REAL NOT NULL,
        PRIMARY KEY (turn_id, position)""",
    # words the agent put in quotation marks that were no exact quote, so the marks were removed
    "unquoted": """
        turn_id INTEGER NOT NULL REFERENCES turns (id),
        words TEXT NOT NULL""",
    "mcp_calls": """
        id INTEGER PRIMARY KEY,
        time TEXT NOT NULL,
        client TEXT,
        tool TEXT NOT NULL,
        arguments TEXT NOT NULL,
        output TEXT NOT NULL,
        failed INTEGER NOT NULL,
        seconds REAL NOT NULL""",
    # which sessions are web chats, and the title each shows in the chat list
    "web_chats": """
        session TEXT PRIMARY KEY,
        time TEXT NOT NULL,
        title TEXT NOT NULL""",
}


def connect() -> sqlite3.Connection:
    """Open the audit database, making its folder, tables and guards the first time.

    Input: none; the path is AUDIT_DB from config.
    Output: an open connection; the caller closes it.
    Why: one file that any SQLite tool can query. Triggers refuse every UPDATE and DELETE,
    so a row cannot be changed or removed through SQL once written.
    """
    AUDIT_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(AUDIT_DB, timeout=10)
    db.execute("PRAGMA journal_mode=WAL")  # readers never block the writers
    for table, columns in TABLES.items():
        db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({columns})")
        for change in ("UPDATE", "DELETE"):
            db.execute(
                f"CREATE TRIGGER IF NOT EXISTS {table}_no_{change.lower()} "
                f"BEFORE {change} ON {table} "
                "BEGIN SELECT RAISE(ABORT, 'the audit log is append-only'); END"
            )
    return db


def log_turn(turn: dict) -> int:
    """Write one chat turn, its tool calls and its inexact quotes, in one transaction.

    Input: the turn from Conversation.ask, with its "tool_calls" and any "unquoted" words.
    Output: the turn's id in the database.
    Why: the audit shows who asked what, which tools the agent called with which inputs,
    what they returned and what the agent answered. They are written together or
    not at all.
    """
    calls = turn["tool_calls"]
    with closing(connect()) as db, db:
        own_tables = ("tool_calls", "unquoted")
        turn_id = _insert(db, "turns", {k: v for k, v in turn.items() if k not in own_tables})
        for position, call in enumerate(calls, 1):
            _insert(db, "agent_tool_calls", {"turn_id": turn_id, "position": position} | call)
        for words in turn.get("unquoted", []):
            _insert(db, "unquoted", {"turn_id": turn_id, "words": words})
    return turn_id


def log_mcp_call(call: dict) -> None:
    """Write one tool call that the MCP server answered.

    Input: the call: "time", "client", "tool", "arguments", "output", "failed", "seconds".
    Output: none.
    Why: any MCP client can use the server, not only our agent, so the server keeps its own
    record of every call it answers.
    """
    with closing(connect()) as db, db:
        _insert(db, "mcp_calls", call)


def log_web_chat(session: str, time: str, title: str) -> None:
    """Note that a session is a web chat, with the title its chat list shows.

    Input: the chat's session id, when it started and its title.
    Output: none; a chat already noted is left as it is.
    Why: the turns alone cannot tell a web chat from a terminal chat or an evaluation run,
    and the web chat lists only its own chats.
    """
    with closing(connect()) as db, db:
        db.execute(
            "INSERT OR IGNORE INTO web_chats (session, time, title) VALUES (?, ?, ?)",
            (session, time, title),
        )


def web_chats() -> list[dict]:
    """List the web chats, the newest first.

    Input: none.
    Output: each chat's "id" (its session id), "time" it started and "title".
    Why: the chat page shows them in its sidebar after a refresh or a restart.
    """
    with closing(connect()) as db:
        rows = db.execute(
            "SELECT session, time, title FROM web_chats ORDER BY time DESC, rowid DESC"
        )
        return [{"id": session, "time": time, "title": title} for session, time, title in rows]


def session_turns(session: str) -> list[dict]:
    """Read back the turns of one session, in order, each with its tool calls.

    Input: the session id.
    Output: each turn's "time", "question", "answer" (None if it failed), "error", "sources",
    "removed_citations" and "tool_calls" (each with tool, arguments, output, failed and
    seconds), as Conversation.ask returned them; [] for an unknown session.
    Why: a chat reopened after a refresh shows what was said, and the agent picks up where
    it stopped. The log is the one record of the conversation, so nothing is kept twice.
    """
    with closing(connect()) as db:
        db.row_factory = sqlite3.Row
        turns = db.execute(
            "SELECT id, time, question, answer, error, sources, removed_citations FROM turns "
            "WHERE session = ? ORDER BY id",
            (session,),
        ).fetchall()
        return [
            {
                "time": turn["time"],
                "question": turn["question"],
                "answer": turn["answer"],
                "error": turn["error"],
                "sources": json.loads(turn["sources"] or "[]"),
                "removed_citations": json.loads(turn["removed_citations"] or "[]"),
                "tool_calls": [
                    {
                        "tool": call["tool"],
                        "arguments": json.loads(call["arguments"]),
                        "output": call["output"],
                        "failed": bool(call["failed"]),
                        "seconds": call["seconds"],
                    }
                    for call in db.execute(
                        "SELECT tool, arguments, output, failed, seconds FROM agent_tool_calls "
                        "WHERE turn_id = ? ORDER BY position",
                        (turn["id"],),
                    )
                ],
            }
            for turn in turns
        ]


def _insert(db: sqlite3.Connection, table: str, row: dict) -> int:
    """Insert one row, storing dicts and lists as JSON.

    Input: an open connection, a table from TABLES and the row as column -> value.
    Output: the new row's id.
    Why: the row's keys name the columns, so a key the table lacks fails loudly instead of
    being dropped from the audit.
    """
    values = [
        json.dumps(value, ensure_ascii=False) if isinstance(value, dict | list) else value
        for value in row.values()
    ]
    columns, marks = ", ".join(row), ", ".join("?" * len(row))
    cursor = db.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", values)
    return cursor.lastrowid
