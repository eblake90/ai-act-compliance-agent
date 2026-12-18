import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding

from ai_act_copilot.ingestion.index import index_units
from ai_act_copilot.ingestion.parse import UNIT_KEYS
from ai_act_copilot.rag.keywords import keyword_index, keyword_search, tokenize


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


def test_every_article_in_a_list_gets_a_token():
    """Each article in a list after "Articles" gets a token; "Article" takes one number."""
    tokens = tokenize("Articles 9, 10(2) and 15")
    assert {"art:9", "art:10", "art:10(2)", "art:15"} <= set(tokens)
    assert "art:10" not in tokenize("Article 6, 10 days later")


def test_keyword_search_applies_the_filters(collection):
    """Keyword search scores every chunk, then keeps only those that pass the filters."""
    keywords = keyword_index(collection)

    found = keyword_search("employment", keywords, {"version": "consolidated"}, k=20)

    assert [node.metadata["citation"] for node in found] == ["Annex III, point 4"]
    assert all(node.metadata["version"] == "consolidated" for node in found)
