import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding

from ai_act_copilot.ingestion.index import index_units
from ai_act_copilot.ingestion.parse import UNIT_KEYS
from ai_act_copilot.mcp_server.application_timeline import application_timeline
from ai_act_copilot.rag import lookup


def unit(version: str, citation: str, text: str, paragraph: str = "", point: str = "") -> dict:
    """Return one stored unit of Article 113, as the parser would."""
    fields = {"version": version, "unit_type": "article", "number": "113", "citation": citation}
    fields |= {"paragraph": paragraph, "point": point, "text": text, "title": "Entry into force"}
    return {key: fields.get(key, "") for key in UNIT_KEYS}


UNITS = [
    unit(
        "consolidated",
        "Article 113",
        "This Regulation shall enter into force on the twentieth day. It shall apply from "
        "2 August 2026.",
    ),
    unit(
        "consolidated",
        "Article 113, point (a)",
        "(a) Chapter I shall apply from 2 February 2025, with the exception of Article 5(1a) "
        "which shall apply from 2 December 2026;",
        "",
        "(a)",
    ),
    unit(
        "consolidated",
        "Article 113, point (c)",
        "(c) Chapter III shall apply from: (i) 2 December 2099 for some; and (ii) 2 August "
        "2098 for others;",
        "",
        "(c)",
    ),
    unit("original", "Article 113", "It shall apply from 2 August 2026."),
]


@pytest.fixture(autouse=True)
def stored(monkeypatch):
    """Index UNITS in a new in-memory collection and let the lookup read it."""
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    collection = client.create_collection(f"test_{uuid.uuid4().hex}")
    index_units(UNITS, collection, MockEmbedding(embed_dim=8), lambda text: len(text.split()))
    monkeypatch.setattr(lookup, "default_collection", lambda: collection)


def test_every_date_in_the_application_article_is_a_milestone_earliest_first():
    milestones = application_timeline()["milestones"]

    assert [(m["date"], m["citation"]) for m in milestones] == [
        ("2025-02-02", "Article 113, point (a)"),
        ("2026-08-02", "Article 113"),
        ("2026-12-02", "Article 113, point (a)"),
        ("2098-08-02", "Article 113, point (c)"),
        ("2099-12-02", "Article 113, point (c)"),
    ]
    assert milestones[0]["text"].startswith("(a) Chapter I shall apply")


def test_each_milestone_names_the_clause_its_date_sits_in():
    clauses = {m["date"]: m["clause"] for m in application_timeline()["milestones"]}

    assert clauses["2025-02-02"] == "(a) Chapter I shall apply from 2 February 2025"
    assert clauses["2026-08-02"] == "It shall apply from 2 August 2026."
    assert clauses["2026-12-02"] == (
        "with the exception of Article 5(1a) which shall apply from 2 December 2026;"
    )
    assert (
        clauses["2098-08-02"] == "(c) Chapter III shall apply from: (ii) 2 August 2098 for others;"
    )


def test_past_dates_apply_and_future_dates_are_upcoming():
    statuses = {m["date"]: m["status"] for m in application_timeline()["milestones"]}

    assert statuses["2025-02-02"] == "applies"
    assert statuses["2099-12-02"] == "upcoming"


def test_the_original_version_gives_its_own_dates():
    result = application_timeline("original")

    assert [m["date"] for m in result["milestones"]] == ["2026-08-02"]
    assert "Article 113 of the original text" in result["note"]
