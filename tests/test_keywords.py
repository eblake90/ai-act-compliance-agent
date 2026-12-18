import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding

from ai_act_copilot.ingestion.index import index_units
from ai_act_copilot.ingestion.parse import UNIT_KEYS
from ai_act_copilot.rag.keywords import (
    annexes_in_roman,
    expand_question,
    fuse,
    keyword_index,
    keyword_search,
    nicknames,
    paragraphs_in_brackets,
    tokenize,
)

GDPR_NOTE = (
    "Regulation (EU) 2016/679 of the European Parliament and of the Council of 27 April 2016"
    " on the protection of natural persons (General Data Protection Regulation)"
    " (OJ L 119, 4.5.2016, p. 1)."
)


@pytest.fixture
def collection():
    """Index Annex III, point 4 in both versions and a recital in a new in-memory collection."""
    chunks = [
        ("original", "annex", "III", "Annex III, point 4", "Employment."),
        ("consolidated", "annex", "III", "Annex III, point 4", "Employment, amended."),
        ("original", "recital", "12", "Recital 12", "A recital."),
    ]
    keys = ("version", "unit_type", "number", "citation", "text")
    units = [{key: dict(zip(keys, chunk)).get(key, "") for key in UNIT_KEYS} for chunk in chunks]
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    collection = client.create_collection(f"test_{uuid.uuid4().hex}")
    index_units(units, collection, MockEmbedding(embed_dim=8), lambda text: len(text.split()))
    return collection


def test_tokenize_adds_reference_tokens_and_stems_words():
    """References become tokens of their own; plain words are stemmed, stopwords dropped."""
    tokens = tokenize("Article 6(1), Annex III, point (a) of Regulation (EU) 2016/679 deployers")

    assert {"art:6", "art:6(1)", "annex:iii", "point:a", "act:2016/679"} <= set(tokens)
    assert "deploy" in tokens
    assert "of" not in tokens


def test_tokenize_matches_us_and_uk_spelling():
    """-ize and -ise spellings, curly quotes and dash variants give the same tokens."""
    assert tokenize("\u2018organization\u2019 high\u2011risk") == tokenize(
        "'organisation' high-risk"
    )


def test_annex_number_in_digits_matches_roman():
    """ "Annex 3" gives the same annex token as "Annex III"."""
    assert "annex:iii" in tokenize("Annex 3")
    assert "annex:iii" in tokenize("Annex III")


def test_annex_number_in_digits_is_rewritten_in_roman():
    """Annex numbers in digits become Roman; article numbers and annexes above 20 stay as given."""
    assert annexes_in_roman("Which systems are in Annex 3?") == "Which systems are in Annex III?"
    assert annexes_in_roman("annexes 14 and Article 3") == "annexes XIV and Article 3"
    assert annexes_in_roman("Annex 25") == "Annex 25"


def test_every_article_in_a_list_gets_a_token():
    """Each article in a list after "Articles" gets a token; "Article" takes one number."""
    tokens = tokenize("Articles 9, 10(2) and 15")
    assert {"art:9", "art:10", "art:10(2)", "art:15"} <= set(tokens)
    assert "art:10" not in tokenize("Article 6, 10 days later")


def test_paragraph_written_out_becomes_brackets():
    """Both ways of writing out a paragraph become the Act's "Article 6(1)"."""
    assert paragraphs_in_brackets("Does Article 6 paragraph 1 apply?") == "Does Article 6(1) apply?"
    assert paragraphs_in_brackets("Is paragraph 2 of Article 50 met?") == "Is Article 50(2) met?"


def test_nicknames_come_from_footnotes_and_skip_clashing_initials():
    """Short titles and their initials map to the act; initials shared by two acts are dropped."""
    other = GDPR_NOTE.replace("2016/679", "2099/1").replace("General Data", "Great Digital")
    texts = [f"Recital 10: Data\nText.\nFootnotes: {GDPR_NOTE} | {other}"]

    names = nicknames(texts)

    gdpr = "Regulation (EU) 2016/679, General Data Protection Regulation"
    assert names["General Data Protection Regulation"] == gdpr
    assert "GDPR" not in names
    assert nicknames([f"Recital 10: Data\nText.\nFootnotes: {GDPR_NOTE}"])["GDPR"] == gdpr


def test_question_with_a_nickname_gets_the_acts_full_name():
    """Initials match in capitals only; the act's number and title are appended once."""
    names = nicknames([f"Recital 10: Data\nText.\nFootnotes: {GDPR_NOTE}"])

    expanded = expand_question(
        "How does GDPR relate to the general data protection regulation?", names
    )

    assert expanded.endswith("? (Regulation (EU) 2016/679, General Data Protection Regulation)")
    assert expand_question("gdpr", names) == "gdpr"


def test_keyword_search_applies_the_filters(collection):
    """Keyword search scores every chunk, then keeps only those that pass the filters."""
    keywords = keyword_index(collection)

    found = keyword_search("employment", keywords, {"version": "consolidated"})

    assert [node.metadata["citation"] for node in found] == ["Annex III, point 4"]
    assert all(node.metadata["version"] == "consolidated" for node in found)


def test_fusion_ranks_ids_found_by_both_searches_first():
    """Reciprocal rank fusion sums 1 / (k + rank) over the lists an id appears in."""
    fused = fuse([["a", "b", "c"], ["c", "d"]], k=60)

    assert [id_ for id_, _ in fused] == ["c", "a", "b", "d"]
    assert fused[0][1] == pytest.approx(1 / 63 + 1 / 61)
