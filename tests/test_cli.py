import contextlib
from collections import Counter
from pathlib import Path

import pytest

from ai_act_copilot import cli
from ai_act_copilot.ingestion import index


@pytest.fixture(autouse=True)
def index_present(monkeypatch):
    """Let commands run without a real index; the guard has its own test."""
    monkeypatch.setattr(cli, "missing_index", lambda: None)


def test_ingest_prints_chunk_counts_per_version(monkeypatch, capsys):
    counts = {
        "original": (Counter({"recital": 1, "article": 2}), Counter(footnotes=5, citations=7)),
        "consolidated": (Counter(article=4), Counter(disclaimer=1)),
    }
    monkeypatch.setattr(cli, "run_ingestion", lambda: counts)

    cli.main(["ingest"])

    assert capsys.readouterr().out.splitlines() == [
        "original: 3 chunks (2 article, 1 recital)",
        "original: left out on purpose: footnotes (5), citations (7)",
        "consolidated: 4 chunks (4 article)",
        "consolidated: left out on purpose: disclaimer (1)",
    ]


def test_failed_command_exits_with_code_one(monkeypatch):
    def fail():
        raise RuntimeError("download failed")

    monkeypatch.setattr(cli, "run_ingestion", fail)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ingest"])

    assert exit_info.value.code == 1


def test_ask_prints_the_notice_the_answer_its_sources_and_dropped_citations(monkeypatch, capsys):
    """ask prints the AI notice, the answer, each source's tag and text, and the removed ones."""
    result = {
        "answer": "Social scoring is banned [Article 5(1), consolidated].",
        "declined": False,
        "sources": [
            {"citation": "Article 5(1)", "version": "consolidated", "text": "(a) Scoring."}
        ],
        "dropped": ["Article 99, original"],
    }
    calls = []
    monkeypatch.setattr(cli, "answer", lambda question, **filters: calls.append(filters) or result)

    cli.main(["ask", "Is social scoring banned?", "--version", "consolidated", "--number", "5"])

    assert calls == [{"version": "consolidated", "unit_type": None, "number": "5"}]
    assert capsys.readouterr().out.splitlines() == [
        cli.NOTICE,
        "",
        "Social scoring is banned [Article 5(1), consolidated].",
        "",
        "Sources:",
        "[Article 5(1), consolidated]",
        "    (a) Scoring.",
        "",
        "Dropped (not among the sources):",
        "[Article 99, original]",
    ]


def test_ask_prints_only_the_notice_and_the_decline(monkeypatch, capsys):
    """A declined question prints the notice and the decline, with no Sources block."""
    result = {"answer": "I can't answer that.", "declined": True, "sources": [], "dropped": []}
    monkeypatch.setattr(cli, "answer", lambda question, **filters: result)

    cli.main(["ask", "Who won the World Cup?"])

    assert capsys.readouterr().out.splitlines() == [cli.NOTICE, "", "I can't answer that."]


def test_ask_without_a_key_exits_with_the_message_and_no_traceback(monkeypatch, capsys):
    """A missing LLM key exits with code 1 and a one-line message instead of a traceback."""

    def no_key(question, **filters):
        raise RuntimeError("LLM_API_KEY is not set")

    monkeypatch.setattr(cli, "answer", no_key)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ask", "Is social scoring banned?"])

    assert exit_info.value.code == "ai-act ask: LLM_API_KEY is not set"
    assert "Traceback" not in capsys.readouterr().err


def test_preview_cuts_a_long_text_after_its_lines_and_marks_the_cut():
    """A long cited text keeps its first lines, indented, and ends with a "…" line."""
    long = cli.preview("word " * 100, lines=2)

    assert long.splitlines()[2:] == ["    …"]
    assert all(line.startswith("    word") and len(line) <= 88 for line in long.splitlines()[:2])
    assert cli.preview("Short text.") == "    Short text."


TURN = {
    "answer": "Chatbots must tell users they talk to an AI [Article 50(1), consolidated].",
    "sources": [
        {
            "citation": "Article 50(1)",
            "version": "consolidated",
            "text": "1. Providers shall ensure that AI systems intended to interact directly ...",
        }
    ],
    "removed_citations": ["Article 52, consolidated"],
}
CALL = {
    "tool": "search_ai_act",
    "arguments": {"query": "chatbot"},
    "seconds": 0.84,
    "failed": False,
}


@pytest.fixture
def agent(monkeypatch):
    """Stand in for the model client, the agent and its conversation; record the questions."""
    asked = []

    @contextlib.asynccontextmanager
    async def fake_open_agent(client):
        yield "agent"

    class FakeConversation:
        def __init__(self, agent, on_tool_call):
            self.on_tool_call = on_tool_call

        async def ask(self, question):
            asked.append(question)
            if question == "break":
                raise TimeoutError("model did not answer")
            self.on_tool_call(CALL)
            return TURN

    monkeypatch.setattr(cli, "chat_client", lambda: "client")
    monkeypatch.setattr(cli, "open_agent", fake_open_agent)
    monkeypatch.setattr(cli, "Conversation", FakeConversation)
    return asked


def reader(*lines):
    """Stand in for input(): give the lines in order, then end the input like Ctrl-D."""
    pending = list(lines)

    def read(prompt):
        if not pending:
            raise EOFError
        return pending.pop(0)

    return read


def test_chat_prints_the_notice_once_then_calls_answer_sources_and_removed(agent, capsys):
    cli.chat(reader("Chatbot duties?", "", "And for deployers?", "exit", "never asked"))

    out = capsys.readouterr().out
    assert out.count(cli.NOTICE) == 1 and out.startswith(cli.NOTICE)
    assert agent == ["Chatbot duties?", "And for deployers?"]
    assert "  tool search_ai_act(query='chatbot') 0.8 s\n" in out
    assert "Copilot: Chatbots must tell users they talk to an AI" in out
    assert "[Article 50(1), consolidated]\n    1. Providers shall ensure" in out
    assert (
        "Removed (no tool showed it, or the Act does not hold it):\n[Article 52, consolidated]"
        in out
    )


def test_failed_turn_is_one_line_and_the_chat_goes_on(agent, capsys):
    cli.chat(reader("break", "Chatbot duties?"))

    out = capsys.readouterr().out
    assert "That question failed (TimeoutError). Please ask again." in out
    assert agent == ["break", "Chatbot duties?"] and "Copilot: Chatbots" in out


def test_chat_without_a_key_exits_with_the_message_and_no_traceback(monkeypatch):
    def no_key():
        raise RuntimeError("LLM_API_KEY is not set: add it to .env (see .env.example).")

    monkeypatch.setattr(cli, "chat_client", no_key)

    with pytest.raises(SystemExit, match="ai-act chat: LLM_API_KEY is not set"):
        cli.chat(reader())


SCORE = {
    "id": "a09",
    "half": "tune",
    "declined": True,
    "right_outcome": True,
    "cites_expected": None,
    "fitting_tool": None,
    "key_facts_found": [],
    "key_facts_missed": [],
    "tools": [],
    "removed": [],
    "tokens": 120,
    "seconds": 1.5,
}


@pytest.fixture
def evaluation(monkeypatch):
    """Stand in for the model, the agent, the run and the save; record what was used."""
    used = {}

    @contextlib.asynccontextmanager
    async def fake_open_agent(client):
        yield "agent"

    async def fake_run(agent, conversations, show, talk=None):
        used["agent"], used["talk"] = agent, talk
        show(SCORE)
        return [SCORE], [["turns"]]

    monkeypatch.setattr(cli, "chat_client", lambda: "client")
    monkeypatch.setattr(cli, "open_agent", fake_open_agent)
    monkeypatch.setattr(cli, "bare_agent", lambda client: "bare")
    monkeypatch.setattr(cli, "all_conversations", lambda: ["conversation"])
    monkeypatch.setattr(cli, "wrong_key_facts", lambda conversations: used.get("wrong", []))
    monkeypatch.setattr(cli, "run", fake_run)
    monkeypatch.setattr(cli.retrieval_evaluation, "main", lambda: print("retrieval table"))
    monkeypatch.setattr(cli, "save", lambda results, turns, path: used.update(path=path))
    monkeypatch.setattr(cli, "write_report", lambda: [Path("report.md"), Path("report.pdf")])
    return used


def test_eval_scores_the_agent_prints_a_line_each_and_the_summary(evaluation, capsys):
    cli.main(["eval"])

    out = capsys.readouterr().out.splitlines()
    assert out[:4] == ["Retrieval: search alone, no model", "retrieval table", "", "The agent"]
    out = out[4:]
    assert out[0].startswith(
        "a09 tune  declined right | cites expected -   | fitting tool -   | key facts 0/0 |"
    )
    assert out[0].endswith("0 tool calls | 0 removed | 1.5 s | 120 tokens")
    assert out[1].startswith("tune: conversations 1, right outcome 1")
    assert out[-1] == "Report: report.md, report.pdf"
    assert evaluation == {"agent": "agent", "talk": None, "path": cli.RESULTS}


def test_eval_report_needs_neither_the_model_nor_the_index(evaluation, monkeypatch, capsys):
    monkeypatch.setattr(cli, "missing_index", lambda: "no index")
    cli.main(["eval", "--report"])
    assert capsys.readouterr().out == "Report: report.md, report.pdf\n" and evaluation == {}

    def nothing_saved():
        raise RuntimeError("first run ai-act eval --bare")

    monkeypatch.setattr(cli, "write_report", nothing_saved)
    cli.main(["eval", "--report"])
    assert capsys.readouterr().out == "No report written: first run ai-act eval --bare.\n"


def test_eval_stops_before_the_model_when_a_key_fact_is_not_in_the_act(evaluation):
    evaluation["wrong"] = ['a01: "x" is not in Article 5, consolidated']

    with pytest.raises(SystemExit, match="key facts not in the Act:\na01"):
        cli.main(["eval"])
    assert "agent" not in evaluation


def test_eval_bare_scores_the_model_alone_and_saves_apart(evaluation):
    cli.main(["eval", "--bare"])

    assert evaluation["talk"] == cli.hold_bare and evaluation["path"] == cli.BARE_RESULTS


def test_commands_stop_when_no_index_is_found(monkeypatch, tmp_path):
    monkeypatch.setattr(index, "INDEX_DIR", tmp_path / "data" / "index")
    monkeypatch.setattr(cli, "missing_index", index.missing_index)

    with pytest.raises(SystemExit, match="ai-act web: no index at .*ai-act ingest"):
        cli.main(["web"])
    assert not (tmp_path / "data").exists()


def test_show_turn_pastes_the_exact_text_of_a_provision_the_agent_shows(capsys):
    source = {"citation": "Article 113", "version": "consolidated", "text": "This Regulation"}
    cli.show_turn(
        {
            "answer": "Article 113:\n{{Article 113, consolidated}}",
            "sources": [source],
            "removed_citations": [],
        }
    )

    out = capsys.readouterr().out
    assert "--- Article 113, consolidated, exact text ---\nThis Regulation\n---" in out
