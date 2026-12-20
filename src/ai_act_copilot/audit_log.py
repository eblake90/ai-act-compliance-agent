"""The audit log: every chat turn and every MCP tool call, kept in one SQLite database."""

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
    "mcp_calls": """
        id INTEGER PRIMARY KEY,
        time TEXT NOT NULL,
        client TEXT,
        tool TEXT NOT NULL,
        arguments TEXT NOT NULL,
        output TEXT NOT NULL,
        failed INTEGER NOT NULL,
        seconds REAL NOT NULL""",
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
    """Write one chat turn and each of its tool calls, in one transaction.

    Input: the turn from Conversation.ask, with its "tool_calls".
    Output: the turn's id in the database.
    Why: the audit shows who asked what, which tools the agent called with which inputs,
    what they returned and what the agent answered. The turn and its calls are written
    together or not at all.
    """
    calls = turn["tool_calls"]
    with closing(connect()) as db, db:
        turn_id = _insert(db, "turns", {k: v for k, v in turn.items() if k != "tool_calls"})
        for position, call in enumerate(calls, 1):
            _insert(db, "agent_tool_calls", {"turn_id": turn_id, "position": position} | call)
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
