"""Fetch the stored text of one unit of the Act by its citation."""

import re

from chromadb.api.models.Collection import Collection
from llama_index.core.schema import TextNode

from ai_act_copilot.rag.pieces import default_collection, join_pieces
from ai_act_copilot.rag.search import to_hit

WHOLE_ARTICLE = re.compile(r"Article (\d+[a-z]?)")
WHOLE_ANNEX = re.compile(r"Annex ([IVX]+)")
# a point named after a unit: written out ("Article 5(1), point (f)", "points (a) to (c)")
# or glued on ("Article 5(1)(f)", "Annex III, point 3(b)")
POINT_MARK = re.compile(r"(?P<unit>.+?)(?:, points? \(.+|(?P<glued>\(\w+\)))")
NUMBER_PART = re.compile(r"\d+|[a-z]+")


def lookup(
    label: str, version: str = "consolidated", collection: Collection | None = None
) -> dict | None:
    """Find the Act's own text for one citation in one version.

    Input: a citation, such as "Article 50(1)", "Recital 44", "Annex III, point 4", a whole
    article or annex ("Article 50", "Annex III") or a point on a unit ("Article 5(1), point
    (f)"); the version; the collection (the one on disk if None).
    Output: {citation, version, title, amendment, text, source_url}, or None if the version
    has no such unit. A whole article or annex joins its units in order; a point gives its
    stored piece if there is one, else the unit it belongs to.
    Why: the text shown under a citation must come from the index, never from the model, and
    an exact filter finds it without a search that could return a near miss.
    """
    collection = collection or default_collection()
    article = WHOLE_ARTICLE.fullmatch(label)
    if article:
        return _whole(label, "article", article[1], version, collection)
    annex = WHOLE_ANNEX.fullmatch(label)
    if annex:
        return _whole(label, "annex", annex[1], version, collection)
    return _unit_or_point(label, version, collection)


def _unit_or_point(label: str, version: str, collection: Collection) -> dict | None:
    """Find a unit by its citation, or the unit a point label names.

    Input: a citation that is not a whole article, the version and the collection.
    Output: the unit (or stored point piece) as lookup returns it, or None.
    Why: "Article 5(1)(f)" and "Article 5(1), points (a) to (c)" name text inside a unit;
    the unit is the closest stored text, but never a whole article the label did not name.
    """
    found = _unit(label, version, collection)
    mark = POINT_MARK.fullmatch(label)
    if found or not mark or WHOLE_ARTICLE.fullmatch(mark["unit"]):
        return found
    if mark["glued"]:
        found = _unit(f"{mark['unit']}, point {mark['glued']}", version, collection)
    return found or _unit_or_point(mark["unit"], version, collection)


def _unit(citation: str, version: str, collection: Collection) -> dict | None:
    """Fetch one unit, or one point piece, by its exact citation.

    Input: the citation, the version and the collection.
    Output: the unit as lookup returns it, rebuilt from its pieces if it was split, or None.
    Why: a split unit is stored only as pieces, each with the unit as its parent.
    """
    chunks = _stored(collection, version, citation=citation) or _stored(
        collection, version, parent=citation
    )
    return _result(citation, version, [join_pieces(chunks)], chunks) if chunks else None


def units(
    unit_type: str, number: str, version: str, collection: Collection | None = None
) -> dict[str, str]:
    """Fetch each unit of one article or annex, rebuilt from its pieces, in the Act's order.

    Input: the unit type ("article" or "annex"), its number, the version and the collection
    (the one on disk if None).
    Output: {citation: text}, such as {"Article 6(1)": "1. ...", "Article 6(1a)": "1a. ..."};
    empty if the version does not have it.
    Why: a whole article reads as its units joined, and comparing two versions goes unit by
    unit.
    """
    collection = collection or default_collection()
    chunks = _stored(collection, version, unit_type=unit_type, number=number)
    return {citation: join_pieces(pieces) for citation, pieces in _by_unit(chunks).items()}


def all_units(version: str, collection: Collection | None = None) -> dict[str, str]:
    """Fetch every unit of every article and annex of one version.

    Input: the version and the collection (the one on disk if None).
    Output: {citation: text}, as units returns for one article or annex.
    Why: a provision that left its place may be anywhere in the other version.
    """
    chunks = _stored(
        collection or default_collection(), version, unit_type={"$in": ["article", "annex"]}
    )
    return {citation: join_pieces(pieces) for citation, pieces in _by_unit(chunks).items()}


def chapter_articles(chapter: str, collection: Collection | None = None) -> tuple[str, list[str]]:
    """List the articles of one chapter, from both versions, in number order.

    Input: the chapter number as the Act writes it, such as "III", and the collection (the
    one on disk if None).
    Output: the chapter's title and its article numbers, such as ("High-risk AI systems",
    ["6", "7", ...]); ("", []) if the Act has no such chapter.
    Why: comparing a chapter means comparing each of its articles, including one that only
    one version has.
    """
    collection = collection or default_collection()
    stored = collection.get(
        where={"$and": [{"unit_type": "article"}, {"chapter": chapter}]}, include=["metadatas"]
    )
    titles = {m["version"]: m["chapter_title"] for m in stored["metadatas"]}
    numbers = {m["number"] for m in stored["metadatas"]}
    order = sorted(
        numbers, key=lambda n: [int(b) if b.isdigit() else b for b in NUMBER_PART.findall(n)]
    )
    return titles.get("consolidated") or titles.get("original", ""), order


def _whole(
    label: str, unit_type: str, number: str, version: str, collection: Collection
) -> dict | None:
    """Fetch every unit of one article or annex and join them in the Act's order.

    Input: the label ("Article 50", "Annex III"), its unit type and number, the version and
    the collection.
    Output: the article or annex as lookup returns it, or None if the version does not have it.
    An annex with more than one section gets a heading line where each section starts.
    Why: a question may cite a whole article or annex, and its paragraphs or points are
    stored one by one.
    """
    chunks = _stored(collection, version, unit_type=unit_type, number=number)
    units = list(_by_unit(chunks).values())
    sections = {pieces[0]["metadata"]["section"] for pieces in units} - {""}
    texts, section = [], ""
    for pieces in units:
        metadata = pieces[0]["metadata"]
        if len(sections) > 1 and metadata["section"] not in ("", section):
            section = metadata["section"]
            texts.append(_section_heading(section, metadata["section_title"]))
        texts.append(join_pieces(pieces))
    return _result(label, version, texts, chunks) if chunks else None


def _section_heading(section: str, title: str) -> str:
    """Write the heading line that opens one section of an annex.

    Input: the section's letter or number and its title (may be empty).
    Output: a line such as "Section B. List of other Union harmonisation legislation".
    Why: in a whole annex read at once, which section a point sits in can change what it
    means (Annex I's Section B laws are treated differently from Section A's), and the
    points' own text does not say it.
    """
    return f"Section {section}. {title}" if title else f"Section {section}"


def _by_unit(chunks: list[dict]) -> dict[str, list[dict]]:
    """Group chunks under the unit they belong to, keeping their order.

    Input: chunks in the Act's order.
    Output: {unit citation: its pieces}; a piece goes under its parent, a whole unit under
    its own citation.
    Why: a long unit is stored as pieces that must be joined back into one text.
    """
    grouped: dict[str, list[dict]] = {}
    for chunk in chunks:
        grouped.setdefault(chunk["parent"] or chunk["citation"], []).append(chunk)
    return grouped


def _stored(collection: Collection, version: str, **fields: str | dict) -> list[dict]:
    """Fetch the chunks of one version whose metadata equals the given fields, in order.

    Input: the collection, the version and the fields, such as citation="Recital 44", each
    with a value or a Chroma condition such as {"$in": [...]}.
    Output: the chunks as hits (score 0), in the Act's order: by paragraph, point and part.
    Why: Chroma returns no set order, and a unit's pieces and an article's paragraphs must
    be read in the order the Act gives them.
    """
    where = [{"version": version}] + [{key: value} for key, value in fields.items()]
    stored = collection.get(where={"$and": where}, include=["documents", "metadatas"])
    chunks = [
        to_hit(TextNode(text=text, metadata=metadata), 0.0) | {"metadata": metadata}
        for text, metadata in zip(stored["documents"], stored["metadatas"], strict=True)
    ]
    return sorted(chunks, key=_act_order)


def _act_order(chunk: dict) -> tuple:
    """Sort key that puts chunks in the Act's order.

    Input: a chunk from _stored.
    Output: its section, paragraph, point and part as numbers and letters, so "1" < "1a" <
    "2" < "10", "(b)" < "(ba)" < "(c)" and annex Section A < Section B; an empty field (an
    intro) comes first.
    Why: plain text order would put paragraph 10 before paragraph 2.
    """
    metadata = chunk["metadata"]
    fields = (metadata["section"], metadata["paragraph"], metadata["point"], metadata["part"])
    return tuple(
        [
            (0, int(bit), "") if bit.isdigit() else (1, 0, bit)
            for bit in NUMBER_PART.findall(f.lower())
        ]
        for f in fields
    )


def _result(citation: str, version: str, texts: list[str], chunks: list[dict]) -> dict:
    """Build lookup's answer from the texts and chunks found.

    Input: the citation asked for, the version, the unit texts in order and their chunks.
    Output: {citation, version, title, amendment, located_in, text, source_url}; the
    amendment is the chunks' shared status, or "amended" if they differ; located_in names an
    article's chapter and section, such as "Chapter III, Section 3" ("" for an annex or recital).
    Why: one shape for a unit, a point and a whole article. The Act sets start dates by
    chapter and section, and an article's text does not say where it sits, so a model left
    to guess can give the wrong date.
    """
    statuses = {chunk["amendment"] for chunk in chunks}
    first = chunks[0]
    return {
        "citation": citation,
        "version": version,
        "title": first["title"],
        "amendment": statuses.pop() if len(statuses) == 1 else "amended",
        "located_in": _located_in(first["metadata"]),
        "text": "\n".join(texts),
        "source_url": first["source_url"],
    }


def _located_in(metadata: dict) -> str:
    """Name the chapter and section an article sits in.

    Input: a chunk's metadata.
    Output: "Chapter III, Section 3", "Chapter II", or "" when it has no chapter (annexes
    and recitals).
    Why: lets a reader match an article to the Act's application dates, which name chapters
    and sections.
    """
    if not metadata["chapter"]:
        return ""
    section = f", Section {metadata['section']}" if metadata["section"] else ""
    return f"Chapter {metadata['chapter']}{section}"
