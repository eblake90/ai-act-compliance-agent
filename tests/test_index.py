import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import MetadataMode

from ai_act_copilot.ingestion import index
from ai_act_copilot.ingestion.index import index_units, to_node
from ai_act_copilot.ingestion.parse import UNIT_KEYS

EMBED = MockEmbedding(embed_dim=8)


def words(text: str) -> int:
    """Stand in for the model's token counter: one token per word."""
    return len(text.split())


def unit(citation: str, text: str = "Some text.", title: str = "") -> dict[str, str]:
    """Return a minimal unit with every key in UNIT_KEYS, as the parser would."""
    fields = {"version": "original", "unit_type": "article", "citation": citation}
    fields |= {"title": title, "text": text}
    return {key: fields.get(key, "") for key in UNIT_KEYS}


@pytest.fixture
def collection():
    """Give each test its own empty in-memory Chroma collection."""
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    return client.create_collection(f"test_{uuid.uuid4().hex}")


def test_to_node_id_and_text():
    """The node id is "version:citation" and the text starts with the citation and title."""
    node = to_node(unit("Article 6(1)", "1. An AI system...", "Classification rules"))

    assert node.id_ == "original:Article 6(1)"
    assert node.text.startswith("Article 6(1): Classification rules\n1. An AI system")
    assert node.metadata["version"] == "original"
    assert "text" not in node.metadata


def test_index_twice_no_duplicates(collection):
    """Indexing the same units twice leaves one chunk per unit."""
    units = [unit("Recital 1"), unit("Recital 2"), unit("Article 6(1)")]

    index_units(units, collection, EMBED, words)
    index_units(units, collection, EMBED, words)

    assert collection.count() == 3


def test_reindex_replaces_changed_text(collection):
    """A rebuild stores the new wording, not the old one Chroma would otherwise keep."""
    index_units([unit("Article 6(1)", "Old wording.")], collection, EMBED, words)
    index_units([unit("Article 6(1)", "New wording.")], collection, EMBED, words)

    [document] = collection.get(ids=["original:Article 6(1)"])["documents"]
    assert "New wording." in document


def test_duplicate_citations_raise(collection):
    """Two units with the same citation raise before anything is written."""
    with pytest.raises(ValueError, match="Article 6"):
        index_units([unit("Article 6"), unit("Article 6")], collection, EMBED, words)
    assert collection.count() == 0


def test_embedding_text_is_heading_and_text_only():
    """Metadata is stored for filtering but left out of the text that gets embedded."""
    node = to_node(unit("Article 6(1)", "1. An AI system...", "Classification rules"))

    assert node.get_content(metadata_mode=MetadataMode.EMBED) == node.text


def test_long_chunks_logged(collection, caplog):
    """Chunks too long for the embedding model are counted in a warning."""
    index_units([unit("Article 5(1)", "word " * 600)], collection, EMBED, words)

    assert "original: 1 chunks have text over 512 tokens that will be cut short" in caplog.text


def test_to_node_adds_chapter_and_section_line():
    """Articles get a second heading line naming their chapter and section; others do not."""
    article = unit("Article 6(1)", "1. An AI system...", "Classification rules")
    article |= {"chapter": "III", "chapter_title": "High-risk AI systems"}
    article |= {"section": "1", "section_title": "Classification of AI systems as high-risk"}

    assert to_node(article).text.splitlines()[:2] == [
        "Article 6(1): Classification rules",
        "Chapter III: High-risk AI systems, Section 1: Classification of AI systems as high-risk",
    ]
    assert to_node(unit("Recital 1", "Text.")).text == "Recital 1\nText."


def test_to_node_ends_with_footnotes_line():
    """A unit's footnotes become the last line of the node text, not metadata."""
    recital = unit("Recital 10", "Regulation (EU) 2016/679 applies.")
    recital["footnotes"] = "Regulation (EU) 2016/679 (General Data Protection Regulation)."

    node = to_node(recital)

    assert node.text.splitlines()[-1] == (
        "Footnotes: Regulation (EU) 2016/679 (General Data Protection Regulation)."
    )
    assert "footnotes" not in node.metadata
    assert to_node(unit("Recital 1", "Text.")).text == "Recital 1\nText."


def test_to_node_names_the_pieces_of_a_split_unit():
    """Pieces get ids "version:parent, part N"; a sentence piece also shows its part number."""
    recital = unit("Recital 9", "Second half.") | {"parent": "Recital 9", "part": "2"}
    point = unit("Article 5(1), point (f)", "1. Prohibited: (f) emotion recognition.")
    point |= {"parent": "Article 5(1)", "part": "8"}

    assert to_node(recital).id_ == "original:Recital 9, part 2"
    assert to_node(recital).text.startswith("Recital 9 (part 2)\n")
    assert to_node(point).id_ == "original:Article 5(1), part 8"
    assert to_node(point).text.startswith("Article 5(1), point (f)\n")
    assert to_node(point).metadata["parent"] == "Article 5(1)"


def test_reading_a_missing_index_raises_without_creating_it(monkeypatch, tmp_path):
    monkeypatch.setattr(index, "INDEX_DIR", tmp_path / "nowhere")

    with pytest.raises(RuntimeError, match="ai-act ingest"):
        index.read_collection()
    assert not (tmp_path / "nowhere").exists()


def test_an_empty_index_counts_as_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(index, "INDEX_DIR", tmp_path / "index")
    index.open_collection()

    assert index.missing_index().startswith("an empty index at ")
