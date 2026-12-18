import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding
from pydantic import Field

from ai_act_copilot.ingestion.index import index_units
from ai_act_copilot.ingestion.parse import UNIT_KEYS
from ai_act_copilot.rag import rerank as rerank_module
from ai_act_copilot.rag.search import fuse, search, stored_number
from ai_act_copilot.rag.vectors import QUERY_INSTRUCTION, vector_index


class RecordingEmbedding(MockEmbedding):
    """Mock embedding that remembers every question it was asked to embed."""

    queries: list[str] = Field(default_factory=list)

    def _get_query_embedding(self, query: str) -> list[float]:
        self.queries.append(query)
        return super()._get_query_embedding(query)


def unit(version: str, unit_type: str, number: str, citation: str, text: str) -> dict[str, str]:
    """Return a unit with every key in UNIT_KEYS, as the parser would."""
    fields = {"version": version, "unit_type": unit_type, "number": number}
    fields |= {"citation": citation, "text": text, "title": "A title"}
    return {key: fields.get(key, "") for key in UNIT_KEYS}


UNITS = [
    unit("original", "article", "6", "Article 6(1)", "Same wording in both."),
    unit("consolidated", "article", "6", "Article 6(1)", "Same wording in both."),
    unit("original", "article", "5", "Article 5(1)", "Old wording."),
    unit("consolidated", "article", "5", "Article 5(1)", "New wording."),
    unit("original", "recital", "12", "Recital 12", "A recital."),
    unit("original", "annex", "III", "Annex III, point 4", "Employment."),
    unit("consolidated", "annex", "III", "Annex III, point 4", "Employment, amended."),
]


def keep_order(question: str, passages: list[str]) -> list[float]:
    """Fake re-ranker that scores passages in the order it gets them, first highest."""
    return [-float(position) for position in range(len(passages))]


@pytest.fixture(autouse=True)
def no_rerank_model(monkeypatch):
    """Use the order-keeping fake instead of downloading the re-ranking model."""
    monkeypatch.setattr(rerank_module, "default_reranker", lambda: keep_order)


@pytest.fixture
def embed():
    """Give each test a fresh recording embedding model."""
    return RecordingEmbedding(embed_dim=8)


@pytest.fixture
def index(embed):
    """Index UNITS in a new in-memory collection and wrap it for search."""
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    collection = client.create_collection(f"test_{uuid.uuid4().hex}")
    index_units(UNITS, collection, embed, lambda text: len(text.split()))
    return vector_index(collection, embed)


def test_filters_return_only_matching_chunks(index):
    """Version, unit type and number filters are exact and combine with AND."""
    hits = search("employment", top_k=10, version="consolidated", unit_type="annex", index=index)

    assert [(h["citation"], h["version"]) for h in hits] == [("Annex III, point 4", "consolidated")]
    assert {h["citation"] for h in search("x", top_k=10, number="5", index=index)} == {
        "Article 5(1)"
    }


def test_annex_filter_accepts_the_number_in_digits(index):
    """An annex number given as "3" finds Annex III."""
    hits = search("employment", top_k=10, unit_type="annex", number="3", index=index)

    assert {h["citation"] for h in hits} == {"Annex III, point 4"}


def test_number_filter_ignores_letter_case(index):
    """An annex number in lower case finds the Act's upper-case "III"."""
    hits = search("employment", top_k=10, unit_type="annex", number="iii", index=index)

    assert {h["citation"] for h in hits} == {"Annex III, point 4"}


def test_article_number_letter_is_lower_case():
    """Article numbers are stored with a lower-case letter, as in "Article 4a"."""
    assert stored_number("4A", "article") == "4a"
    assert stored_number("4A", None) == "4a"


def test_same_wording_in_both_versions_is_one_hit(index):
    """A chunk identical in both versions merges; a chunk that changed stays as two hits."""
    hits = search("article", top_k=10, unit_type="article", index=index)

    versions = sorted((h["citation"], h["version"]) for h in hits)
    assert versions == [
        ("Article 5(1)", "consolidated"),
        ("Article 5(1)", "original"),
        ("Article 6(1)", "original, consolidated"),
    ]


def test_hit_holds_the_acts_text_without_heading(index):
    """The hit's text is the Act's wording; the citation and title are separate fields."""
    [hit] = search("recital", unit_type="recital", index=index)

    assert hit["text"] == "A recital."
    assert (hit["citation"], hit["title"], hit["number"]) == ("Recital 12", "A title", "12")


def test_question_is_embedded_with_the_query_instruction(index, embed):
    """The model sees the instruction in front of the question, as bge expects."""
    search("Is emotion recognition at work allowed?", index=index)

    assert embed.queries == [QUERY_INSTRUCTION + "Is emotion recognition at work allowed?"]


def test_annex_number_in_digits_reaches_the_searches_in_roman(index, embed):
    """The searches see "Annex III" when the question says "Annex 3"."""
    search("Which systems are listed in Annex 3?", index=index)

    assert embed.queries == [QUERY_INSTRUCTION + "Which systems are listed in Annex III?"]


@pytest.mark.parametrize("bad", [{"version": "latest"}, {"unit_type": "chapter"}])
def test_unknown_filter_value_raises(index, bad):
    """An unknown version or unit type is refused with the allowed values."""
    with pytest.raises(ValueError, match="must be one of"):
        search("anything", index=index, **bad)


def test_reranker_scores_set_the_order_and_top_k(index):
    """Hits follow the re-ranker's scores; it sees the question and heading plus text."""
    seen = {}

    def fake(question: str, passages: list[str]) -> list[float]:
        seen.update(question=question, passages=passages)
        return [2.0 if "amended" in p else 1.0 if "recital" in p else -1.0 for p in passages]

    hits = search("employment", top_k=2, index=index, reranker=fake)

    assert [(h["citation"], h["score"]) for h in hits] == [
        ("Annex III, point 4", 2.0),
        ("Recital 12", 1.0),
    ]
    assert seen["question"] == "employment"
    assert "Annex III, point 4: A title\nEmployment, amended." in seen["passages"]


def test_fusion_ranks_ids_found_by_both_searches_first():
    """Reciprocal rank fusion sums 1 / (k + rank) over the lists an id appears in."""
    fused = fuse([["a", "b", "c"], ["c", "d"]], k=60)

    assert [id_ for id_, _ in fused] == ["c", "a", "b", "d"]
    assert fused[0][1] == pytest.approx(1 / 63 + 1 / 61)
