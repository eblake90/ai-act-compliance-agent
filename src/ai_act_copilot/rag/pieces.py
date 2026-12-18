"""Turn hits that are pieces of a split unit back into the whole unit the Act wrote."""

import os
from functools import cache

from chromadb.api.models.Collection import Collection
from llama_index.core.schema import TextNode

from ai_act_copilot.ingestion.index import open_collection
from ai_act_copilot.rag.search import to_hit


@cache
def _default_collection() -> Collection:
    """Open the collection on disk once per process.

    Input: none.
    Output: the "ai_act" collection in data/index.
    Why: expanding pieces reads from it after every search.
    """
    return open_collection()


def expand_pieces(hits: list[dict], collection: Collection | None = None) -> list[dict]:
    """Replace each hit that is a piece of a split unit with the whole unit.

    Input: search hits, best first, and the collection they came from (the one on disk if
    None).
    Output: the hits in the same order, where pieces become their parent unit: citation is the
    parent, text is the unit as the Act reads it, score is the best score of its pieces, and
    "matched" lists the pieces that were hit. Several pieces of one unit become one hit, at
    the place of the best. A piece hit in both versions is rebuilt from the consolidated text,
    and stays "original, consolidated" only if every piece of the unit reads the same in both.
    Hits that are not pieces are kept as they are, with "matched" = [citation].
    Why: a piece is the right size to find, but the reader needs the whole paragraph: an
    obligation's point (f) means little without the sentence it completes.
    """
    collection = collection or _default_collection()
    expanded: list[dict] = []
    place: dict[tuple[str, str], int] = {}
    for hit in hits:
        if not hit["parent"]:
            expanded.append(hit | {"matched": [hit["citation"]]})
            continue
        label = hit["citation"]
        if hit["citation"] == hit["parent"]:
            label += f" (part {hit['part']})"
        source = "consolidated" if "," in hit["version"] else hit["version"]
        key = (hit["parent"], source)
        if key in place:
            unit = expanded[place[key]]
            unit["score"] = max(unit["score"], hit["score"])
            if label not in unit["matched"]:
                unit["matched"].append(label)
            continue
        place[key] = len(expanded)
        expanded.append(_whole_unit(hit, source, collection) | {"matched": [label]})
    return expanded


def _whole_unit(hit: dict, source: str, collection: Collection) -> dict:
    """Rebuild the unit a piece was split from.

    Input: a hit that is a piece, the version to rebuild from and the collection.
    Output: the hit with the parent's citation, the whole text, the footnotes of all its
    pieces, their shared amendment status ("amended" if they differ), an empty parent and
    part, and the version rule of expand_pieces.
    Why: the pieces are stored in the index, so the unit needs no second copy.
    """
    pieces = _pieces(collection, hit["parent"], source)
    version = source
    if "," in hit["version"]:
        original = _pieces(collection, hit["parent"], "original")
        if [piece["text"] for piece in original] == [piece["text"] for piece in pieces]:
            version = hit["version"]
    notes = [note for piece in pieces for note in piece["footnotes"].split(" | ") if note]
    statuses = {piece["amendment"] for piece in pieces}  # one status for all, else "amended"
    return hit | {
        "citation": hit["parent"],
        "version": version,
        "text": join_pieces(pieces),
        "footnotes": " | ".join(dict.fromkeys(notes)),
        "amendment": statuses.pop() if len(statuses) == 1 else "amended",
        "parent": "",
        "part": "",
        "source_url": pieces[0]["source_url"],
    }


def _pieces(collection: Collection, parent: str, version: str) -> list[dict]:
    """Fetch every piece of one unit in one version, in order.

    Input: the collection, the unit's citation and the version.
    Output: the pieces as hits (score 0), ordered by part.
    Why: one query per unit gets all its pieces, whichever were found by the search.
    """
    stored = collection.get(
        where={"$and": [{"version": version}, {"parent": parent}]},
        include=["documents", "metadatas"],
    )
    pieces = [
        to_hit(TextNode(text=text, metadata=metadata), 0.0)
        for text, metadata in zip(stored["documents"], stored["metadatas"], strict=True)
    ]
    return sorted(pieces, key=lambda piece: int(piece["part"]))


def join_pieces(pieces: list[dict]) -> str:
    """Put the text of a split unit back together.

    Input: all pieces of one unit in one version, ordered by part.
    Output: the unit's text as the Act reads it.
    Why: pieces split by sentences join as they are; pieces split by points each repeat the
    unit's intro, so the intro is kept once and each point follows it.
    """
    texts: dict[str, str] = {}
    for piece in pieces:  # a point too long for one piece was split again by sentences
        citation = piece["citation"]
        texts[citation] = (
            f"{texts[citation]} {piece['text']}" if citation in texts else piece["text"]
        )
    if len(texts) == 1:
        return next(iter(texts.values()))
    shared = os.path.commonprefix(list(texts.values()))
    intro = shared[: shared.rfind(" ") + 1]  # the shared start runs on into "(" of the labels
    return " ".join(filter(None, [intro.strip(), *(text[len(intro) :] for text in texts.values())]))
