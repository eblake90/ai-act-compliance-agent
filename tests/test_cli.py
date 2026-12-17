from collections import Counter

import pytest

from ai_act_copilot import cli


def test_ingest_prints_chunk_counts_per_version(monkeypatch, capsys):
    counts = {"original": Counter({"recital": 1, "article": 2}), "consolidated": Counter(article=4)}
    monkeypatch.setattr(cli, "run_ingestion", lambda: counts)

    cli.main(["ingest"])

    assert capsys.readouterr().out.splitlines() == [
        "original: 3 chunks (2 article, 1 recital)",
        "consolidated: 4 chunks (4 article)",
    ]


def test_failed_command_exits_with_code_one(monkeypatch):
    def fail():
        raise RuntimeError("download failed")

    monkeypatch.setattr(cli, "run_ingestion", fail)

    with pytest.raises(SystemExit) as exit_info:
        cli.main(["ingest"])

    assert exit_info.value.code == 1
