"""Search the indexed AI Act: run meaning and keyword search, fuse them, return the hits."""

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode

from ai_act_copilot.config import VERSIONS
from ai_act_copilot.ingestion.index import node_heading
from ai_act_copilot.rag.keywords import (
    CANDIDATES,
    default_keyword_index,
    expand_question,
    fuse,
    keyword_index,
    keyword_search,
    roman,
)
from ai_act_copilot.rag.vectors import default_index, meaning_search

UNIT_TYPES = ("document", "recital", "article", "annex")
HIT_KEYS = ("unit_type", "number", "title", "amendment", "parent", "part", "source_url")


def search(
    question: str,
    top_k: int = 5,
    version: str | None = None,
    unit_type: str | None = None,
    number: str | None = None,
    index: VectorStoreIndex | None = None,
) -> list[dict]:
    """Find the chunks of the Act that best match a question, within optional filters.

    Input: the question; how many hits to return; filters on version ("original" or
    "consolidated"), unit_type ("document", "recital", "article", "annex") and number (such
    as "6" or "III"); and an index to search (the one on disk if None).
    Output: the hits, best first, each with citation, version, text (the Act's own words),
    footnotes, score and the metadata in HIT_KEYS. The score is the fused rank score, so it
    orders hits but is not a similarity. A chunk worded the same in both versions is one hit
    with version "original, consolidated".
    Why: meaning search finds paraphrases, keyword search finds exact terms; fusing the two
    covers both. Filters answer "only Annex III" or "only the law in force" exactly.
    """
    if version not in (None, *VERSIONS):
        raise ValueError(f"version must be one of {', '.join(VERSIONS)}, not {version!r}")
    if unit_type not in (None, *UNIT_TYPES):
        raise ValueError(f"unit_type must be one of {', '.join(UNIT_TYPES)}, not {unit_type!r}")
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, not {top_k}")
    if index is None:
        index, keywords = default_index(), default_keyword_index()
    else:
        keywords = keyword_index(index.vector_store.client)
    question = expand_question(question, keywords["nicknames"])
    if unit_type == "annex" and number:
        number = roman(number)  # "3" finds Annex III
    wanted = {"version": version, "unit_type": unit_type, "number": number}
    wanted = {key: value for key, value in wanted.items() if value}
    by_meaning = meaning_search(question, index, wanted, max(CANDIDATES, top_k))
    by_keyword = keyword_search(question, keywords, wanted)
    nodes = {node.node_id: node for node in by_meaning + by_keyword}
    ranked = fuse([[node.node_id for node in by_meaning], [node.node_id for node in by_keyword]])
    return _merge_versions([_hit(nodes[id_], score) for id_, score in ranked])[:top_k]


def _hit(node: BaseNode, score: float) -> dict:
    """Turn a retrieved node into a plain search hit.

    Input: a node from the index and its similarity score.
    Output: citation, version, the Act's text without the heading lines, footnotes, score and
    the metadata in HIT_KEYS.
    Why: callers need the wording and the citation, not LlamaIndex objects or the heading that
    was only added to help the embedding.
    """
    metadata = node.metadata
    body = node.text.removeprefix(node_heading(metadata) + "\n")
    text, _, footnotes = body.partition("\nFootnotes: ")
    hit = {"citation": metadata["citation"], "version": metadata["version"], "text": text}
    return hit | {"footnotes": footnotes, "score": score} | {k: metadata[k] for k in HIT_KEYS}


def _merge_versions(hits: list[dict]) -> list[dict]:
    """Join the two copies of a chunk that reads the same in both versions.

    Input: hits, best first.
    Output: the same hits in order, where a pair with the same citation and text becomes one
    hit with version "original, consolidated" and the consolidated copy's other fields.
    Why: an unchanged article would otherwise fill two of the top places with one text; the
    consolidated copy is kept because it is the law as it stands now.
    """
    merged: dict[tuple[str, str], dict] = {}
    for hit in hits:
        key = (hit["citation"], hit["text"])
        if key not in merged:
            merged[key] = hit
        elif merged[key]["version"] != hit["version"]:
            kept = hit if hit["version"] == "consolidated" else merged[key]
            merged[key] = kept | {"version": ", ".join(VERSIONS), "score": merged[key]["score"]}
    return list(merged.values())
