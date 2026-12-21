import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding
from mcp.server.mcpserver.exceptions import ToolError

from ai_act_copilot.ingestion.index import index_units
from ai_act_copilot.ingestion.parse import UNIT_KEYS
from ai_act_copilot.mcp_server.compare_versions import MOVED, _same_words, compare_versions
from ai_act_copilot.rag import lookup
from ai_act_copilot.rag.citations import named_units

CHAPTERS = {
    "1": ("I", "General provisions"),
    "6": ("III", "High-risk AI systems"),
    "8": ("IV", "Transparency"),
    "9": ("V", "Models"),
}
RULE = "Providers may exceptionally process sensitive personal data to detect and correct bias"
TWIN = "List the Member States in which the system has been placed on the market"


def paragraph(version: str, number: str, label: str, text: str) -> dict:
    """Return one stored paragraph of an article, as the parser would."""
    chapter, title = CHAPTERS.get(number, CHAPTERS["6"])
    fields = {"version": version, "unit_type": "article", "number": number, "paragraph": label}
    fields |= {"chapter": chapter, "chapter_title": title}
    fields |= {"citation": f"Article {number}({label})", "text": text, "title": "A title"}
    return {key: fields.get(key, "") for key in UNIT_KEYS}


UNITS = [
    paragraph("original", "6", "1", "1. First."),
    paragraph("original", "6", "2", "2. Second,  as adopted."),
    paragraph("original", "6", "3", "3. Third."),
    paragraph("original", "6", "4", "4. Fourth."),
    paragraph("consolidated", "6", "1", "1. First."),
    paragraph("consolidated", "6", "1a", "1a. Inserted."),
    paragraph("consolidated", "6", "2", "2. Second, as amended."),
    paragraph("consolidated", "6", "4", "4.  Fourth."),
    paragraph("original", "1", "1", "1. Same."),
    paragraph("consolidated", "1", "1", "1. Same."),
    paragraph("consolidated", "4a", "1", "1. New article."),
    paragraph("original", "7", "1", "1. Kept."),
    paragraph("consolidated", "7", "1", "1. Kept."),
    paragraph("original", "8", "5", f"5. {RULE}, if strictly necessary."),  # moves to 9(1a)
    paragraph("original", "8", "6", f"6. {TWIN}."),  # deleted, though 9(2) always said the same
    paragraph("consolidated", "8", "7", "7. A new rule in words of its own."),
    paragraph("consolidated", "9", "1a", f"1a. {RULE}, where strictly necessary."),
    paragraph("original", "9", "2", f"2. {TWIN}."),
    paragraph("consolidated", "9", "2", f"2. {TWIN}."),
]


@pytest.fixture(autouse=True)
def stored(monkeypatch):
    """Index UNITS in a new in-memory collection and let the lookup read it."""
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    collection = client.create_collection(f"test_{uuid.uuid4().hex}")
    index_units(UNITS, collection, MockEmbedding(embed_dim=8), lambda text: len(text.split()))
    monkeypatch.setattr(lookup, "default_collection", lambda: collection)


def test_each_changed_unit_comes_with_its_change_and_both_wordings_in_the_acts_order():
    result = compare_versions(article_number="6")

    assert [(c["citation"], c["change"]) for c in result["changed"]] == [
        ("Article 6(1a)", "inserted"),
        ("Article 6(2)", "amended"),
        ("Article 6(3)", "deleted"),
    ]
    assert result["changed"][1]["original"] == "2. Second,  as adopted."
    assert result["changed"][1]["consolidated"] == "2. Second, as amended."
    assert result["changed"][2]["consolidated"] == ""
    assert result["unchanged"] == ["Article 6(1)", "Article 6(4)"]  # spacing is not a change
    assert (
        result["summary"] == "Article 6: 3 of 5 units changed (1 inserted, 1 amended, 1 deleted)."
    )


def test_an_unchanged_article_says_so():
    assert compare_versions(article_number="1")["summary"] == "Article 1: no changes."


def test_an_article_only_in_the_consolidated_version_is_all_inserted():
    result = compare_versions(article_number="4A")

    assert result["summary"] == "Article 4a: 1 of 1 units changed (1 inserted)."


def test_an_unknown_article_is_an_error():
    with pytest.raises(ToolError, match="Article 999 is not in the EU AI Act."):
        compare_versions(article_number="999")


def test_a_chapter_gives_the_changed_units_of_its_articles_and_the_articles_left_unchanged():
    result = compare_versions(chapter_number="3")

    assert [(c["citation"], c["change"]) for c in result["changed"]] == [
        ("Article 4a(1)", "inserted"),
        ("Article 6(1a)", "inserted"),
        ("Article 6(2)", "amended"),
        ("Article 6(3)", "deleted"),
    ]
    assert result["unchanged"] == ["Article 7"]
    assert result["summary"] == (
        "Chapter III (High-risk AI systems): 2 of 3 articles changed, "
        "4 units in all (2 inserted, 1 amended, 1 deleted)."
    )
    assert compare_versions(chapter_number="I")["summary"] == (
        "Chapter I (General provisions): no changes."
    )


def test_a_rule_whose_words_are_now_in_another_chapter_is_moved_not_deleted():
    result = compare_versions(article_number="8")

    moved, deleted, inserted = result["changed"]
    assert moved["change"] == "moved elsewhere"
    assert moved["note"].startswith(
        "Article 8(5), original: moved to Article 9(1a), consolidated; wording 88% the same."
    )
    assert moved["original"].startswith("5. Prov") and moved["consolidated"].startswith("1a. Prov")
    assert "Article 9" in named_units(result)  # shown by the tool, so the agent may cite it
    assert inserted["change"] == "inserted" and "note" not in inserted
    assert result["summary"].endswith("(1 inserted, 1 deleted, 1 moved elsewhere).")
    assert deleted["citation"] == "Article 8(6)"


def test_the_new_place_says_where_the_rule_came_from():
    [here] = compare_versions(chapter_number="V")["changed"]

    assert here["change"] == "moved here"
    assert here["note"] == (
        "Article 9(1a), consolidated: moved from Article 8(5), original; wording 88% the same."
    )
    assert here["original"].startswith("5. Prov") and here["consolidated"].startswith("1a. Prov")


def test_a_deleted_rule_with_no_new_twin_warns_to_search_first():
    deleted = compare_versions(article_number="8")["changed"][1]

    # Article 9(2) has the same words, but it had them before: nothing moved there
    assert deleted["change"] == "deleted" and deleted["consolidated"] == ""
    assert "search for the rule before saying it no longer exists" in deleted["note"]


def test_words_count_as_the_same_only_in_the_same_order():
    assert _same_words("One two THREE.", "one, two three") == 1
    assert _same_words("one two three four", "one two five six") == 0.5  # under MOVED
    assert _same_words("one two three four", "four three two one") < MOVED
    assert _same_words("one two three four five", "one two three six seven") == MOVED


def test_exactly_one_of_article_annex_or_chapter_is_needed():
    for given in ({}, {"article_number": "6", "chapter_number": "III"}):
        with pytest.raises(ToolError, match="one of them"):
            compare_versions(**given)
    with pytest.raises(ToolError, match="Chapter XII is not in the EU AI Act."):
        compare_versions(chapter_number="12")
