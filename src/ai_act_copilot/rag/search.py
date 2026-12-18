"""Search the indexed AI Act: meaning and keyword search, fused, then re-ranked."""

from collections import defaultdict

from llama_index.core import VectorStoreIndex
from llama_index.core.schema import BaseNode

from ai_act_copilot.config import VERSIONS
from ai_act_copilot.ingestion.index import FOOTNOTES, node_heading
from ai_act_copilot.rag.keywords import default_keyword_index, keyword_index, keyword_search
from ai_act_copilot.rag.rerank import Reranker, rerank
from ai_act_copilot.rag.rewrite import (
    annexes_in_roman,
    expand_question,
    paragraphs_in_brackets,
    roman,
)
from ai_act_copilot.rag.vectors import default_index, meaning_search

CANDIDATES = 20  # chunks each search hands to the fusion step, and fusion to the re-ranker
RRF_K = 60  # the usual constant in reciprocal rank fusion; it is not tuned here
UNIT_TYPES = ("document", "recital", "article", "annex")
HIT_KEYS = ("unit_type", "number", "title", "amendment", "parent", "part", "source_url")


def search(
    question: str,
    top_k: int = 5,
    version: str | None = None,
    unit_type: str | None = None,
    number: str | None = None,
    index: VectorStoreIndex | None = None,
    reranker: Reranker | None = None,
) -> list[dict]:
    """Find the chunks of the Act that best answer a question, within optional filters.

    Input: the question; how many hits to return; filters on version ("original" or
    "consolidated"), unit_type ("document", "recital", "article", "annex") and number (such
    as "6" or "III"); an index to search and a re-ranker (the ones on disk if None).
    Output: the hits, best first, each with citation, version, text (the Act's own words),
    footnotes, score and the metadata in HIT_KEYS. The score is the re-ranker's raw score (a
    logit: higher is better, it can be negative). A chunk worded the same in both versions is
    one hit with version "original, consolidated".
    Why: meaning search finds paraphrases, keyword search finds exact terms, and fusing the
    two gives the re-ranker a wide list to put in order. Filters answer "only Annex III" or
    "only the law in force" exactly.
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
    question = paragraphs_in_brackets(annexes_in_roman(question))
    question = expand_question(question, keywords["nicknames"])
    if number:
        number = stored_number(number, unit_type)
    wanted = {"version": version, "unit_type": unit_type, "number": number}
    wanted = {key: value for key, value in wanted.items() if value}
    by_meaning = meaning_search(question, index, wanted, max(CANDIDATES, top_k))
    by_keyword = keyword_search(question, keywords, wanted, CANDIDATES)
    nodes = {node.node_id: node for node in by_meaning + by_keyword}
    ranked = fuse([[node.node_id for node in by_meaning], [node.node_id for node in by_keyword]])
    hits = [to_hit(nodes[id_], score) for id_, score in ranked]
    # the re-ranker reads the heading and the Act's text, not the footnotes
    passages = {
        (hit["citation"], hit["text"]): nodes[id_].text.partition(FOOTNOTES)[0]
        for hit, (id_, _) in zip(hits, ranked, strict=True)
    }
    candidates = _merge_versions(hits)[: max(CANDIDATES, top_k)]
    texts = [passages[hit["citation"], hit["text"]] for hit in candidates]
    return rerank(question, candidates, texts, reranker)[:top_k]


def stored_number(number: str, unit_type: str | None) -> str:
    """Write a unit number the way the index stores it.

    Input: the number a caller filters on, such as "3", "iii" or "4A", and the unit type.
    Output: "III" for an annex given as "3" or "iii", "4a" for "4A"; others as given.
    Why: the number filter is an exact match, so "4A" or "iii" would quietly find nothing.
    """
    number = roman(number) if unit_type == "annex" else number
    return number.upper() if number.isalpha() else number.lower()


def to_hit(node: BaseNode, score: float) -> dict:
    """Turn a retrieved node into a plain search hit.

    Input: a node from the index and its similarity score.
    Output: citation, version, the Act's text without the heading lines, footnotes, score and
    the metadata in HIT_KEYS.
    Why: callers need the wording and the citation, not LlamaIndex objects or the heading that
    was only added to help the embedding.
    """
    metadata = node.metadata
    body = node.text.removeprefix(node_heading(metadata) + "\n")
    text, _, footnotes = body.partition(FOOTNOTES)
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


def fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Combine ranked lists of chunk ids by reciprocal rank fusion.

    Input: lists of ids, best first, and the fusion constant k.
    Output: (id, score) pairs, best first, where score is the sum of 1 / (k + rank) over the
    lists the id appears in.
    Why: meaning and keyword scores are on different scales; ranks are not, so fusing on
    rank needs no weights to tune.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, 1):
            scores[id_] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
