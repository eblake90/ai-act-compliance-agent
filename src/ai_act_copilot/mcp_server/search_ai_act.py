"""The search tool: find the units of the AI Act that best match a query."""

import re
from typing import Annotated, Literal, TypedDict

from pydantic import Field

from ai_act_copilot.rag.answer import DECLINE_BELOW
from ai_act_copilot.rag.pieces import expand_pieces
from ai_act_copilot.rag.search import search

NO_MATCH = (
    "The AI Act has no good match for this query. Do not answer from memory: say that the "
    "Act's text does not cover it, or search again in the Act's own words."
)

Version = Literal["original", "consolidated"]
UnitType = Literal["document", "recital", "article", "annex"]


class Unit(TypedDict):
    citation: str
    version: str
    title: str
    amendment: str
    text: str
    matched: list[str]
    score: float
    source_url: str


class Found(TypedDict):
    results: list[Unit]
    note: str


def search_ai_act(
    query: Annotated[
        str, Field(min_length=3, max_length=500, description="What to look for, in plain words.")
    ],
    version: Annotated[
        Version | None, Field(description="Search one version only; leave out to search both.")
    ] = None,
    unit_type: Annotated[
        UnitType | None, Field(description="Search one kind of unit only, such as annex.")
    ] = None,
    number: Annotated[
        str | None,
        Field(
            max_length=10,
            description='Search one article or annex only, such as "6" or "III"; without '
            "unit_type, a number means an article and a Roman numeral an annex.",
        ),
    ] = None,
    top_k: Annotated[int, Field(ge=1, le=10, description="How many units to return.")] = 5,
) -> Found:
    """Search the EU AI Act by meaning and keywords and return the best matching units.

    Input: a query and optional filters on version, unit type and article or annex number
    (a number without a unit type is read as an article, a Roman numeral as an annex).
    Output: whole units (a paragraph, point, recital or annex point), best first, each with
    its citation, version, amendment status, text, the pieces that matched, score and link.
    Version "original, consolidated" means the unit reads the same in both. Units scoring
    below the decline line are left out; no results and a note mean the Act has no good match.
    Why: use it for any question about what the Act says when the article is not known; use
    get_article when it is.
    """
    if number and not unit_type:  # "3" alone would also match Recital 3
        unit_type = "annex" if re.fullmatch(r"[IVXivx]+", number) else "article"
    hits = search(query, top_k, version, unit_type, number)
    hits = [hit for hit in hits if hit["score"] >= DECLINE_BELOW]  # weak hits only cost tokens
    if not hits:
        return {"results": [], "note": NO_MATCH}
    return {"results": [_unit(hit) for hit in expand_pieces(hits)], "note": ""}


def _unit(hit: dict) -> Unit:
    """Keep the fields of a search hit that a client needs.

    Input: a hit from expand_pieces.
    Output: the hit's citation, version, title, amendment, text, matched, score and link.
    Why: the hit also carries internal fields (parent, part, footnotes) that would only cost
    the agent's model tokens.
    """
    return {key: hit[key] for key in Unit.__annotations__}
