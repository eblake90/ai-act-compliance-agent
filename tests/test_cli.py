from collections import Counter

import pytest

from ai_act_copilot import cli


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
