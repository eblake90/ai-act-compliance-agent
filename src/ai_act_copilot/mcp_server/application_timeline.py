"""The timeline tool: from which date each part of the Act applies."""

import re
from datetime import date, datetime
from typing import Annotated, Literal, TypedDict

from pydantic import Field

from ai_act_copilot.mcp_server.search_ai_act import Version
from ai_act_copilot.rag.lookup import units

APPLICATION_ARTICLE = "113"  # "Entry into force and application", the same number in both versions
DATE = re.compile(
    r"\d{1,2} (?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December) \d{4}"
)
# Where one rule ends and the next begins: after a sentence, a ";" or a ":" that opens
# sub-points, and before an exception.
CLAUSE_BREAK = re.compile(r"(?<=[.;:]) |(?=, with the exception of)")
SUB_POINT = re.compile(r"\([ivx]+\) ")  # "(i) 2 December 2027 as regards ..."
NOTE = (
    "Dates from Article {number} of the {version} text, as stored. Other articles can set "
    "their own dates, such as transitional rules for systems already on the market: find "
    "them with search_ai_act."
)


class Milestone(TypedDict):
    date: str
    status: Literal["applies", "upcoming"]
    citation: str
    clause: str
    text: str


class Timeline(TypedDict):
    milestones: list[Milestone]
    note: str


def application_timeline(
    version: Annotated[
        Version,
        Field(description="consolidated for the dates in force; original for the 2024 dates."),
    ] = "consolidated",
) -> Timeline:
    """List the dates from which each part of the EU AI Act applies, earliest first.

    Input: the version to read; consolidated holds the dates in force.
    Output: one milestone per date in the Act's application article: the date (YYYY-MM-DD),
    whether it already applies today or is upcoming, the citation, the clause that names
    what applies from then, and the whole unit's wording.
    Why: use it for "when do these rules apply?"; the dates are read from the Act's own
    text, so they follow its amendments instead of what a model remembers.
    """
    milestones = [
        _milestone(found, citation, text)
        for citation, text in units("article", APPLICATION_ARTICLE, version).items()
        for found in DATE.findall(text)
    ]
    return {
        "milestones": sorted(milestones, key=lambda m: m["date"]),
        "note": NOTE.format(number=APPLICATION_ARTICLE, version=version),
    }


def _milestone(found: str, citation: str, text: str) -> Milestone:
    """Turn one date found in a unit into a milestone.

    Input: the date as the Act writes it ("2 December 2027"), and the unit's citation and text.
    Output: the milestone, with the date in ISO form, its status against today's date and the
    clause the date sits in (a sub-point such as "(i)" with the lead-in before it).
    Why: ISO dates sort and compare; the status saves the agent working out today's date; one
    unit can hold several dates, such as an exception that applies later than its rule.
    """
    day = datetime.strptime(found, "%d %B %Y").date()
    status = "applies" if day <= date.today() else "upcoming"
    clause = next(c for c in CLAUSE_BREAK.split(text) if found in c)
    clause = clause.lstrip(", ").removeprefix("and ")
    if SUB_POINT.match(clause):  # a sub-point names the systems; its lead-in names the rules
        clause = f"{text.split(': ')[0]}: {clause}"
    return {
        "date": day.isoformat(),
        "status": status,
        "citation": citation,
        "clause": clause,
        "text": text,
    }
