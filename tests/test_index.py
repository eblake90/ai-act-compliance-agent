import uuid

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.schema import MetadataMode

from ai_act_copilot.ingestion.index import index_units, to_node
from ai_act_copilot.ingestion.load import UNIT_KEYS

EMBED = MockEmbedding(embed_dim=8)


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

    index_units(units, collection, EMBED)
    index_units(units, collection, EMBED)

    assert collection.count() == 3


def test_reindex_replaces_changed_text(collection):
    """A rebuild stores the new wording, not the old one Chroma would otherwise keep."""
    index_units([unit("Article 6(1)", "Old wording.")], collection, EMBED)
    index_units([unit("Article 6(1)", "New wording.")], collection, EMBED)

    [document] = collection.get(ids=["original:Article 6(1)"])["documents"]
    assert "New wording." in document


def test_duplicate_citations_raise(collection):
    """Two units with the same citation raise before anything is written."""
    with pytest.raises(ValueError, match="Article 6"):
        index_units([unit("Article 6"), unit("Article 6")], collection, EMBED)
    assert collection.count() == 0


def test_embedding_text_is_heading_and_text_only():
    """Metadata is stored for filtering but left out of the text that gets embedded."""
    node = to_node(unit("Article 6(1)", "1. An AI system...", "Classification rules"))

    assert node.get_content(metadata_mode=MetadataMode.EMBED) == node.text


def test_long_chunks_logged(collection, caplog):
    """Chunks too long for the embedding model are counted in a warning."""
    index_units([unit("Article 5(1)", "word " * 400)], collection, EMBED)

    assert "original: 1 chunks over 380 words will be cut short" in caplog.text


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
