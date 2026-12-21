import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding

from ai_act_copilot.ingestion.index import index_units
from ai_act_copilot.ingestion.parse import UNIT_KEYS
from ai_act_copilot.rag.lookup import lookup

INTRO = "1. The following shall be prohibited:"


def unit(version: str, unit_type: str, number: str, citation: str, text: str, **fields) -> dict:
    """Return a stored unit with every key in UNIT_KEYS, as the parser would."""
    fields |= {"version": version, "unit_type": unit_type, "number": number}
    fields |= {"citation": citation, "text": text, "title": "A title", "source_url": "u"}
    return {key: fields.get(key, "") for key in UNIT_KEYS}


def article(version: str, citation: str, paragraph: str, text: str, **fields) -> dict:
    """Return a stored paragraph, or a piece of one, of the article its citation names."""
    number = citation.split()[1].split("(")[0]
    return unit(version, "article", number, citation, text, paragraph=paragraph, **fields)


UNITS = [  # out of the Act's order on purpose: the lookup must put them back
    article("consolidated", "Article 50(10)", "10", "10. Tenth."),
    article("consolidated", "Article 50(2)", "2", "2. Second."),
    article("consolidated", "Article 50(1)", "1", "1. First, as amended.", amendment="replaced"),
    article("original", "Article 50(1)", "1", "1. First, as adopted."),
    article("consolidated", "Article 5(2)", "2", "2. Second."),
    *(
        article(
            "consolidated",
            f"Article 5(1), point ({label})",
            "1",
            f"{INTRO} {text}",
            point=f"({label})",
            parent="Article 5(1)",
            part=part,
        )
        for part, label, text in [("2", "b", "(b) scraping."), ("1", "a", "(a) scoring;")]
    ),
    article("consolidated", "Article 5(1a)", "1a", "1a. Inserted.", amendment="inserted"),
    article(
        "consolidated", "Article 26(1)", "1", "1. Deployers shall.", chapter="III", section="3"
    ),
    unit("consolidated", "annex", "III", "Annex III, point 4", "4. Employment: (a) hiring."),
    *(
        unit(
            "consolidated",
            "annex",
            "VIII",
            f"Annex VIII, Section {section}, point {point}",
            f"{section}{point}.",
            section=section,
            section_title="Other laws" if section == "B" else "",
            point=point,
        )
        for section, point in [("B", "1"), ("A", "10"), ("A", "2")]
    ),
    unit("consolidated", "annex", "VIII", "Annex VIII", "Intro."),
    unit("original", "recital", "44", "Recital 44", "Emotion recognition is unreliable."),
]


@pytest.fixture
def stored():
    """Index UNITS in a new in-memory collection."""
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    collection = client.create_collection(f"test_{uuid.uuid4().hex}")
    index_units(UNITS, collection, MockEmbedding(embed_dim=8), lambda text: len(text.split()))
    return collection


def test_paragraph_is_found_with_its_title_amendment_and_link(stored):
    """A paragraph's citation gives its stored text and details."""
    assert lookup("Article 50(1)", collection=stored) == {
        "citation": "Article 50(1)",
        "version": "consolidated",
        "title": "A title",
        "amendment": "replaced",
        "located_in": "",
        "text": "1. First, as amended.",
        "source_url": "u",
    }


def test_whole_article_joins_its_paragraphs_in_the_acts_order(stored):
    """A whole article reads paragraph 1, 1a, 2 ... 10, with a split paragraph rebuilt once."""
    assert lookup("Article 50", collection=stored)["text"].splitlines() == [
        "1. First, as amended.",
        "2. Second.",
        "10. Tenth.",
    ]
    whole = lookup("Article 5", collection=stored)
    assert whole["text"].splitlines() == [
        f"{INTRO} (a) scoring; (b) scraping.",
        "1a. Inserted.",
        "2. Second.",
    ]
    assert whole["amendment"] == "amended"  # its paragraphs differ, so it is marked amended


def test_whole_annex_reads_its_sections_and_points_in_the_acts_order(stored):
    """A whole annex reads its intro, then Section A points 2 and 10, then Section B."""
    whole = lookup("Annex VIII", collection=stored)
    assert whole["citation"] == "Annex VIII"
    assert whole["text"].splitlines() == [
        "Intro.",
        "Section A",
        "A2.",
        "A10.",
        "Section B. Other laws",
        "B1.",
    ]
    assert lookup("Annex VIII", version="original", collection=stored) is None


def test_point_gives_its_stored_piece_however_it_is_written(stored):
    """A point label, written out or glued, gives its piece; a range gives the whole unit."""
    piece = f"{INTRO} (b) scraping."

    assert lookup("Article 5(1), point (b)", collection=stored)["text"] == piece
    assert lookup("Article 5(1)(b)", collection=stored)["text"] == piece
    assert lookup("Article 5(1), points (a) to (b)", collection=stored)["text"] == (
        f"{INTRO} (a) scoring; (b) scraping."
    )


def test_annex_point_and_a_point_inside_it(stored):
    """An annex point is found by its citation; a point inside it gives the annex point."""
    assert lookup("Annex III, point 4", collection=stored)["text"] == "4. Employment: (a) hiring."
    assert lookup("Annex III, point 4(a)", collection=stored)["citation"] == "Annex III, point 4"


def test_unknown_citation_is_none_and_never_a_wider_unit(stored):
    """A citation the version lacks gives None, not the article or annex around it."""
    assert lookup("Article 5(9)", collection=stored) is None
    assert lookup("Article 77", collection=stored) is None
    assert lookup("Annex IV, point 1", collection=stored) is None


def test_version_is_respected(stored):
    """Each version gives its own text, and a unit only in the other version is None."""
    assert lookup("Article 50(1)", "original", stored)["text"] == "1. First, as adopted."
    assert lookup("Recital 44", collection=stored) is None
    assert lookup("Recital 44", "original", stored)["text"] == "Emotion recognition is unreliable."


def test_an_article_says_which_chapter_and_section_it_sits_in(stored):
    """The Act's dates name chapters and sections, so a looked-up article carries both."""
    assert lookup("Article 26", collection=stored)["located_in"] == "Chapter III, Section 3"
    assert lookup("Annex III", collection=stored)["located_in"] == ""
