"""Embed parsed units and store them in ChromaDB, one chunk per unit."""

import logging
from collections import Counter

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import TextNode
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from ai_act_copilot.config import COLLECTION, EMBED_MODEL, INDEX_DIR, MODEL_DIR, VERSIONS
from ai_act_copilot.ingestion.load import download, left_out, parse_consolidated, parse_original

logger = logging.getLogger(__name__)

PARSERS = {"original": parse_original, "consolidated": parse_consolidated}
# Limit: bge-small reads at most 512 tokens (about 380 words); longer chunks are embedded
# from their start only. Upgrade when retrieval misses text deep in long paragraphs.
LONG_CHUNK_WORDS = 380


def to_node(unit: dict[str, str]) -> TextNode:
    """Wrap one unit as a LlamaIndex node ready to embed.

    Input: one parsed unit.
    Output: a node with id "version:citation"; its text is "citation: title", then
    "Chapter III: name, Section 1: name" for articles, then the unit's text, then
    "Footnotes: ..." if it cites any. The other fields are metadata, stored but not embedded.
    Why: a stable id lets a rebuild replace the chunk, and the citation and chapter in the text
    help a search for "Article 6" or "high-risk AI systems" find it. Footnotes give the full
    names of acts the text cites by number, such as "General Data Protection Regulation".
    """
    heading = f"{unit['citation']}: {unit['title']}" if unit["title"] else unit["citation"]
    place = [
        f"{kind} {number}: {name}"
        for kind, number, name in [
            ("Chapter", unit["chapter"], unit["chapter_title"]),
            ("Section", unit["section"], unit["section_title"]),
        ]
        if name
    ]
    if place:
        heading += "\n" + ", ".join(place)
    text = f"{heading}\n{unit['text']}"
    if unit["footnotes"]:
        text += f"\nFootnotes: {unit['footnotes']}"
    metadata = {key: value for key, value in unit.items() if key not in ("text", "footnotes")}
    return TextNode(
        id_=f"{unit['version']}:{unit['citation']}",
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=list(metadata),
    )


def index_units(
    units: list[dict[str, str]], collection: Collection, embed_model: BaseEmbedding
) -> int:
    """Embed units and store them in Chroma, replacing what was stored for their version.

    Input: parsed units, the Chroma collection and the embedding model.
    Output: the number of chunks stored.
    Why: clearing the version first makes a rebuild exact, and failing on duplicate ids
    stops two units from silently overwriting each other.
    """
    nodes = [to_node(unit) for unit in units]
    duplicates = sorted(id_ for id_, n in Counter(node.id_ for node in nodes).items() if n > 1)
    if duplicates:
        raise ValueError(f"Duplicate chunk ids would overwrite each other: {duplicates}")
    # Chroma's add keeps the old text for an id that already exists, so clear the version first.
    versions = sorted({unit["version"] for unit in units})
    for version in versions:
        collection.delete(where={"version": version})
    long_chunks = sum(len(node.text.split()) > LONG_CHUNK_WORDS for node in nodes)
    if long_chunks:
        logger.warning(
            "%s: %d chunks over %d words will be cut short when embedded.",
            ", ".join(versions),
            long_chunks,
            LONG_CHUNK_WORDS,
        )
    storage = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection)
    )
    VectorStoreIndex(nodes, storage_context=storage, embed_model=embed_model)
    return len(nodes)


def run_ingestion() -> dict[str, tuple[Counter[str], Counter[str]]]:
    """Build the search index from scratch for both versions of the Act.

    Input: none; sources, paths and the embedding model come from config.
    Output: for each version, the number of units by type (recital, article, annex) and the
    number of text blocks left out by kind (footnotes, citations, ...).
    Why: one entry point runs bronze (download) to silver (parse) to gold (index); the model
    is cached in data/models so it is downloaded once.
    """
    client = chromadb.PersistentClient(str(INDEX_DIR), Settings(anonymized_telemetry=False))
    collection = client.get_or_create_collection(COLLECTION)
    embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL, cache_dir=str(MODEL_DIR))
    counts = {}
    for version, source in VERSIONS.items():
        html = download(source["celex"]).read_text(encoding="utf-8")
        units = PARSERS[version](html)
        index_units(units, collection, embed_model)
        counts[version] = (Counter(unit["unit_type"] for unit in units), left_out(html))
    return counts
