import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding

from ai_act_copilot.ingestion.index import index_units
from ai_act_copilot.ingestion.parse import UNIT_KEYS
from ai_act_copilot.rag.pieces import expand_pieces, join_pieces

INTRO = "1. The following shall be prohibited:"


def piece(version: str, citation: str, parent: str, part: str, text: str) -> dict[str, str]:
    """Return a piece of a split unit with every key in UNIT_KEYS, as the parser would."""
    number = parent.split()[1].split("(")[0]
    fields = {"version": version, "unit_type": "article", "number": number, "citation": citation}
    fields |= {"text": text, "title": "A title", "parent": parent, "part": part}
    return {key: fields.get(key, "") for key in UNIT_KEYS}


PIECES = [
    *(
        piece(version, f"Article 5(1), point ({label})", "Article 5(1)", part, f"{INTRO} {text}")
        for version in ("original", "consolidated")
        for part, label, text in [("1", "a", "(a) scoring;"), ("2", "b", "(b) scraping.")]
    ),
    piece("original", "Article 9(2)", "Article 9(2)", "1", "First sentence."),
    piece("original", "Article 9(2)", "Article 9(2)", "2", "Second sentence."),
    piece("consolidated", "Article 9(2)", "Article 9(2)", "1", "First sentence."),
    piece("consolidated", "Article 9(2)", "Article 9(2)", "2", "Changed sentence."),
]


@pytest.fixture
def pieces():
    """Index PIECES in a new in-memory collection."""
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    collection = client.create_collection(f"test_{uuid.uuid4().hex}")
    embed = MockEmbedding(embed_dim=8)
    index_units(PIECES, collection, embed, lambda text: len(text.split()))
    return collection


def found(citation: str, version: str, score: float, parent: str = "", part: str = "") -> dict:
    """Return a minimal search hit."""
    return {
        "citation": citation,
        "version": version,
        "score": score,
        "parent": parent,
        "part": part,
    }


def test_point_pieces_rebuild_with_the_intro_once():
    """Each point piece repeats the intro; the rebuilt unit has it once, then every point."""
    points = [p for p in PIECES if p["version"] == "original" and p["parent"] == "Article 5(1)"]

    assert join_pieces(points) == f"{INTRO} (a) scoring; (b) scraping."


def test_sentence_pieces_join_as_they_are():
    """Pieces split by sentences, which share one citation, are joined with a space."""
    sentences = [p for p in PIECES if p["version"] == "original" and p["parent"] == "Article 9(2)"]

    assert join_pieces(sentences) == "First sentence. Second sentence."


def test_two_pieces_of_one_unit_become_one_hit(pieces):
    """Both pieces are listed in matched; the unit takes the best score and the first place."""
    both = "original, consolidated"
    hits = [
        found("Article 5(1), point (b)", both, 2.0, "Article 5(1)", "2"),
        found("Recital 12", "original", 1.5),
        found("Article 5(1), point (a)", both, 1.0, "Article 5(1)", "1"),
    ]

    expanded = expand_pieces(hits, pieces)

    assert [(h["citation"], h["score"]) for h in expanded] == [
        ("Article 5(1)", 2.0),
        ("Recital 12", 1.5),
    ]
    assert expanded[0]["matched"] == ["Article 5(1), point (b)", "Article 5(1), point (a)"]
    assert expanded[0]["text"] == f"{INTRO} (a) scoring; (b) scraping."
    assert (expanded[0]["parent"], expanded[0]["part"]) == ("", "")


def test_unit_keeps_both_versions_only_if_every_piece_reads_the_same(pieces):
    """A unit that changed in any piece is rebuilt from, and labelled, the consolidated text."""
    both = "original, consolidated"
    hits = [
        found("Article 5(1), point (a)", both, 1.0, "Article 5(1)", "1"),
        found("Article 9(2)", both, 0.5, "Article 9(2)", "1"),
    ]

    same, changed = expand_pieces(hits, pieces)

    assert same["version"] == both
    assert (changed["version"], changed["text"]) == (
        "consolidated",
        "First sentence. Changed sentence.",
    )
    assert changed["matched"] == ["Article 9(2) (part 1)"]


def test_hit_that_is_not_a_piece_is_unchanged(pieces):
    """A whole unit passes through, with matched set to its own citation."""
    hit = found("Recital 12", "original", 1.5) | {"text": "A recital."}

    assert expand_pieces([hit], pieces) == [hit | {"matched": ["Recital 12"]}]
