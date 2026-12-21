"""Embed parsed units and store them in ChromaDB, one chunk per unit."""

import logging
from collections import Counter
from collections.abc import Callable

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.config import Settings
from fastembed import TextEmbedding
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import TextNode
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

from ai_act_copilot.config import COLLECTION, EMBED_MODEL, INDEX_DIR, MODEL_DIR, VERSIONS
from ai_act_copilot.ingestion.download import download
from ai_act_copilot.ingestion.parse import left_out, parse_consolidated, parse_original

logger = logging.getLogger(__name__)

PARSERS = {"original": parse_original, "consolidated": parse_consolidated}
# bge-small reads at most 512 tokens; text past that would not be embedded, so longer units
# are split below SPLIT_TOKENS, which leaves room for the "(part 2)" added to a heading. Only
# the heading and the Act's text count: footnotes come last and cannot be split by sentence.
MAX_TOKENS = 512
SPLIT_TOKENS = 500
FOOTNOTES = "\nFootnotes: "  # what separates a chunk's text from its footnotes


def to_node(unit: dict[str, str]) -> TextNode:
    """Wrap one unit as a LlamaIndex node ready to embed.

    Input: one parsed unit.
    Output: a node with id "version:citation" ("version:parent, part N" for a piece of a split
    unit); its text is "citation: title" (with "(part N)" for a piece split by sentences), then
    "Chapter III: name, Section 1: name" for articles, then the unit's text, then
    "Footnotes: ..." if it cites any. The other fields are metadata, stored but not embedded.
    Why: a stable id lets a rebuild replace the chunk, and the citation and chapter in the text
    help a search for "Article 6" or "high-risk AI systems" find it. Footnotes give the full
    names of acts the text cites by number, such as "General Data Protection Regulation".
    """
    text = f"{node_heading(unit)}\n{unit['text']}"
    if unit["footnotes"]:
        text += f"{FOOTNOTES}{unit['footnotes']}"
    metadata = {key: value for key, value in unit.items() if key not in ("text", "footnotes")}
    return TextNode(
        id_=f"{unit['version']}:{unit['parent']}, part {unit['part']}"
        if unit["part"]
        else f"{unit['version']}:{unit['citation']}",
        text=text,
        metadata=metadata,
        excluded_embed_metadata_keys=list(metadata),
    )


def node_heading(unit: dict[str, str]) -> str:
    """Write the heading lines that start a unit's node text.

    Input: a unit, or a stored chunk's metadata (it holds the same fields, without the text).
    Output: "citation: title" (with "(part N)" for a piece split by sentences), then for
    articles a second line "Chapter III: name, Section 1: name".
    Why: one definition serves ingestion, which embeds the heading, and search, which takes it
    off again to return the Act's own text.
    """
    label = unit["citation"]
    if unit["part"] and unit["citation"] == unit["parent"]:
        label += f" (part {unit['part']})"
    heading = f"{label}: {unit['title']}" if unit["title"] else label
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
    return heading


def open_collection() -> Collection:
    """Open the ChromaDB collection on disk, creating it if it does not exist yet.

    Input: none; the path and collection name come from config.
    Output: the "ai_act" collection in data/index.
    Why: ingestion writes to it and search reads from it, so both open it the same way.
    """
    client = chromadb.PersistentClient(str(INDEX_DIR), Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(COLLECTION)


def missing_index() -> str | None:
    """Say why the index cannot be read, or nothing when it is there and filled.

    Input: none; the path comes from config.
    Output: a short message naming the folder looked in, or None if the index holds chunks.
    Why: data/index is relative to the folder a command starts in. Started anywhere else,
    opening it would quietly create a new, empty index there, and every search would then
    fail with an unclear error. An empty index left behind by such a start is caught too.
    """
    if not (INDEX_DIR / "chroma.sqlite3").exists():
        found = "no index"
    elif not open_collection().count():
        found = "an empty index"
    else:
        return None
    return (
        f"{found} at {INDEX_DIR.resolve()}. "
        "Run ai-act ingest, or start ai-act from the project folder."
    )


def read_collection() -> Collection:
    """Open the collection for reading, refusing when there is no index.

    Input: none.
    Output: the "ai_act" collection in data/index.
    Why: search and lookup only read; they must never create an empty index by accident.
    """
    if problem := missing_index():
        raise RuntimeError(problem)
    return open_collection()


def embedding_model() -> FastEmbedEmbedding:
    """Load the local embedding model named in config.

    Input: none; the model name comes from EMBED_MODEL and is cached in data/models.
    Output: the LlamaIndex wrapper around the FastEmbed model.
    Why: chunks and questions must be embedded by the same model, or their vectors cannot be
    compared.
    """
    return FastEmbedEmbedding(model_name=EMBED_MODEL, cache_dir=str(MODEL_DIR))


def index_units(
    units: list[dict[str, str]],
    collection: Collection,
    embed_model: BaseEmbedding,
    count_tokens: Callable[[str], int],
) -> int:
    """Embed units and store them in Chroma, replacing what was stored for their version.

    Input: parsed units, the Chroma collection, the embedding model and its token counter.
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
    long_chunks = sum(_act_tokens(unit, count_tokens) > MAX_TOKENS for unit in units)
    if long_chunks:
        logger.warning(
            "%s: %d chunks have text over %d tokens that will be cut short when embedded.",
            ", ".join(versions),
            long_chunks,
            MAX_TOKENS,
        )
    storage = StorageContext.from_defaults(
        vector_store=ChromaVectorStore(chroma_collection=collection)
    )
    VectorStoreIndex(nodes, storage_context=storage, embed_model=embed_model)
    return len(nodes)


def _act_tokens(unit: dict[str, str], count_tokens: Callable[[str], int]) -> int:
    """Count the tokens of a unit's node text without its footnotes line.

    Input: one unit and the model's token counter.
    Output: the number of tokens in its heading lines and text.
    Why: the Act's wording must fit in what the model reads; a long footnotes line at the end
    may run past the limit, as it cannot be split without splitting a footnote.
    """
    return count_tokens(to_node(unit | {"footnotes": ""}).text)


def token_counter() -> Callable[[str], int]:
    """Count tokens the way the embedding model does.

    Input: none; the model comes from config.
    Output: a function from text to its number of tokens, special tokens included.
    Why: the model's own tokenizer is the only exact measure of what it will read.
    """
    tokenizer = TextEmbedding(EMBED_MODEL, cache_dir=str(MODEL_DIR)).model.tokenizer
    tokenizer.no_truncation()
    return lambda text: len(tokenizer.encode(text).ids)


def run_ingestion() -> dict[str, tuple[Counter[str], Counter[str]]]:
    """Build the search index from scratch for both versions of the Act.

    Input: none; sources, paths and the embedding model come from config.
    Output: for each version, the number of chunks by type (document, recital, article, annex),
    each piece of a split unit counted as one, and the number of text blocks left out by kind
    (page header and footer lines, ...).
    Why: one entry point runs bronze (download) to silver (parse) to gold (index); the model
    is cached in data/models so it is downloaded once.
    """
    collection = open_collection()
    embed_model = embedding_model()
    count_tokens = token_counter()
    counts = {}
    for version, source in VERSIONS.items():
        html = download(source["celex"]).read_text(encoding="utf-8")
        units = PARSERS[version](html, lambda unit: _act_tokens(unit, count_tokens) > SPLIT_TOKENS)
        index_units(units, collection, embed_model, count_tokens)
        counts[version] = (Counter(unit["unit_type"] for unit in units), left_out(html))
    return counts
