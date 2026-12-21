"""The table of contents resource: the Act's outline, built from the index's own labels."""

from typing import TypedDict

from ai_act_copilot.config import VERSIONS
from ai_act_copilot.mcp_server.search_ai_act import Version
from ai_act_copilot.rag.lookup import NUMBER_PART
from ai_act_copilot.rag.pieces import default_collection

ROMAN = {"I": 1, "V": 5, "X": 10}


class Entry(TypedDict):
    number: str
    title: str


class Section(TypedDict):
    section: str
    title: str
    articles: list[Entry]


class Chapter(TypedDict):
    chapter: str
    title: str
    sections: list[Section]


class Contents(TypedDict):
    version: str
    source_url: str
    recitals: int
    chapters: list[Chapter]
    annexes: list[Entry]


def table_of_contents(version: Version) -> Contents:
    """List the chapters, sections, articles and annexes of one version of the Act.

    Input: the version, "original" or "consolidated"; the index on disk is read.
    Output: the number of recitals, each chapter with its sections and their articles
    (number and title) in the Act's order, and each annex (number and title). An article
    outside any section sits in a section with an empty name.
    Why: a reader or a model can see what the Act holds before searching it, and the outline
    comes from the stored text, so it cannot list an article the index does not have.
    """
    stored = default_collection().get(where={"version": version}, include=["metadatas"])[
        "metadatas"
    ]
    articles = {m["number"]: m for m in stored if m["unit_type"] == "article"}
    chapters: dict[str, Chapter] = {}
    for number in sorted(articles, key=_article_order):
        unit = articles[number]
        chapter = chapters.setdefault(
            unit["chapter"],
            {"chapter": unit["chapter"], "title": unit["chapter_title"], "sections": []},
        )
        sections = chapter["sections"]
        if not sections or sections[-1]["section"] != unit["section"]:
            sections.append(
                {"section": unit["section"], "title": unit["section_title"], "articles": []}
            )
        sections[-1]["articles"].append({"number": number, "title": unit["title"]})
    annexes = {m["number"]: m["title"].split(" - ")[0] for m in stored if m["unit_type"] == "annex"}
    return {
        "version": version,
        "source_url": VERSIONS[version]["url"],
        "recitals": len({m["number"] for m in stored if m["unit_type"] == "recital"}),
        "chapters": list(chapters.values()),
        "annexes": [
            {"number": number, "title": annexes[number]}
            for number in sorted(annexes, key=_roman_value)
        ],
    }


def _article_order(number: str) -> list:
    """Sort key that puts article numbers in the Act's order, such as 4 < 4a < 5 < 10.

    Input: an article number as stored.
    Output: its digits as a number, then any letters.
    Why: plain text order would put Article 10 before Article 4.
    """
    return [int(bit) if bit.isdigit() else bit for bit in NUMBER_PART.findall(number)]


def _roman_value(numeral: str) -> int:
    """Read a Roman numeral, such as "XIV" as 14.

    Input: an annex number as stored.
    Output: its value.
    Why: annexes are numbered in Roman numerals, and text order would put Annex IX before
    Annex V.
    """
    values = [ROMAN[letter] for letter in numeral]
    return sum(-v if v < after else v for v, after in zip(values, values[1:] + [0], strict=True))
