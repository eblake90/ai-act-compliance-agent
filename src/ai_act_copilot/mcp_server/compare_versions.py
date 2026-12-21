"""The version tool: what changed in one article, annex or chapter between the two versions."""

import re
from difflib import SequenceMatcher
from typing import Annotated, Literal, NotRequired, TypedDict

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ai_act_copilot.mcp_server.get_article import AnnexNumber, ArticleNumber, unit_label
from ai_act_copilot.rag.lookup import all_units, chapter_articles, units
from ai_act_copilot.rag.rewrite import roman

Change = Literal["amended", "inserted", "deleted", "moved elsewhere", "moved here"]
# The share of words, in the same order, from which a new provision counts as the old one in a
# new place. Over the whole Act the two real moves share 95% and 82%, and no other pair of a
# removed and a new provision more than 40%.
MOVED = 0.6
SEARCH_FIRST = (
    "Not at this place any more, and no new provision repeats its words. It may have been"
    " rewritten: search for the rule before saying it no longer exists."
)
ChapterNumber = Annotated[
    str | None,
    Field(pattern=r"^([IVXivx]{1,5}|\d{1,2})$", description='A chapter number, such as "III".'),
]


class Place(TypedDict):
    citation: str


class Changed(TypedDict):
    citation: str
    change: Change
    original: str
    consolidated: str
    note: NotRequired[str]
    other_place: NotRequired[Place]


class Comparison(TypedDict):
    citation: str
    summary: str
    changed: list[Changed]
    unchanged: list[str]


def compare_versions(
    article_number: ArticleNumber = None,
    annex_number: AnnexNumber = None,
    chapter_number: ChapterNumber = None,
) -> Comparison:
    """Show what changed in one article, annex or chapter between the original Act and today's text.

    Input: article_number, annex_number or chapter_number (one of them).
    Output: a one-line summary, each changed paragraph or point with its change (amended,
    inserted, deleted, moved elsewhere or moved here) and both wordings (empty where a version
    lacks it), and what did not change: the units of the article or annex, or the articles of
    the chapter. A rule that moved names its other place, anywhere in the Act, in its note.
    Why: the original Regulation (EU) 2024/1689 has since been amended; use this when the
    user asks what changed, or whether a rule they know still reads the same. Pass
    chapter_number when the question covers a whole chapter, so that no changed article is
    missed.
    """
    if len([n for n in (article_number, annex_number, chapter_number) if n]) != 1:
        raise ToolError("Give article_number, annex_number or chapter_number: one of them.")
    moves = _moves()
    if chapter_number:
        return _compare_chapter(roman(chapter_number).upper(), moves)
    return _compare(unit_label(article_number, annex_number), moves)


def _moves() -> dict[str, Changed]:
    """Find the provisions that left their place and turned up in another one.

    Input: none; reads both versions from the index.
    Output: the change to report under each citation involved: the old place ("moved
    elsewhere") and the new one ("moved here"), with both wordings.
    Why: the versions are compared place by place, so a rule that moved to another article or
    chapter looks deleted, and a reader would think it no longer exists. Only provisions new
    in the consolidated text are searched: words that also stood elsewhere before did not move.
    """
    original, consolidated = all_units("original"), all_units("consolidated")
    new = {citation: text for citation, text in consolidated.items() if citation not in original}
    moves: dict[str, Changed] = {}
    for old, before in original.items():
        if old in consolidated or not new:
            continue
        same, place = max((_same_words(before, text), citation) for citation, text in new.items())
        if same < MOVED:
            continue
        wording = f"wording {same:.0%} the same."
        texts = {"original": before, "consolidated": new[place]}
        moves[old] = {
            "citation": old,
            "change": "moved elsewhere",
            **texts,
            "note": f"{old}, original: moved to {place}, consolidated; {wording} Read the whole"
            " article or annex it moved to: the rule may have been widened or narrowed there.",
            "other_place": {"citation": place},
        }
        moves[place] = {
            "citation": place,
            "change": "moved here",
            **texts,
            "note": f"{place}, consolidated: moved from {old}, original; {wording}",
            "other_place": {"citation": old},
        }
    return moves


def _same_words(before: str, after: str) -> float:
    """Score how much of two texts is the same words in the same order.

    Input: two texts.
    Output: from 0 (nothing in common) to 1 (the same words).
    Why: a plain word comparison gives the same result every time and needs no model.
    """
    words = [re.findall(r"\w+", text.casefold()) for text in (before, after)]
    return SequenceMatcher(None, *words, autojunk=False).ratio()


def _compare(label: str, moves: dict[str, Changed]) -> Comparison:
    """Compare one article or annex unit by unit.

    Input: the label, such as "Article 6" or "Annex III", and the moves from _moves().
    Output: the comparison compare_versions returns for it.
    Why: a chapter is compared article by article with the same rule.
    """
    unit_type, number = label.split()
    original = units(unit_type.lower(), number, "original")
    consolidated = units(unit_type.lower(), number, "consolidated")
    if not original and not consolidated:
        raise ToolError(f"{label} is not in the EU AI Act.")
    changed, unchanged = [], []
    for citation in _in_order(original, consolidated):
        before, after = original.get(citation, ""), consolidated.get(citation, "")
        if before.split() == after.split():  # spacing differences are not changes
            unchanged.append(citation)
        elif citation in moves:
            changed.append(moves[citation])
        else:
            change = "inserted" if not before else "deleted" if not after else "amended"
            unit = {
                "citation": citation,
                "change": change,
                "original": before,
                "consolidated": after,
            }
            changed.append(unit | ({"note": SEARCH_FIRST} if change == "deleted" else {}))
    total = len(changed) + len(unchanged)
    return {
        "citation": label,
        "summary": f"{label}: {len(changed)} of {total} units changed ({_counts(changed)})."
        if changed
        else f"{label}: no changes.",
        "changed": changed,
        "unchanged": unchanged,
    }


def _compare_chapter(number: str, moves: dict[str, Changed]) -> Comparison:
    """Compare every article of one chapter.

    Input: the chapter number as the Act writes it, such as "III", and the moves from
    _moves().
    Output: the comparison: the changed units of every article in the chapter, in order, and
    the articles with no change.
    Why: one call answers "what changed in this chapter?", which would otherwise take a
    search and a call for each article.
    """
    title, numbers = chapter_articles(number)
    if not numbers:
        raise ToolError(f"Chapter {number} is not in the EU AI Act.")
    changed, unchanged = [], []
    for article in numbers:
        comparison = _compare(f"Article {article}", moves)
        changed += comparison["changed"]
        if not comparison["changed"]:
            unchanged.append(comparison["citation"])
    label = f"Chapter {number} ({title})"
    articles = len(numbers) - len(unchanged)
    return {
        "citation": f"Chapter {number}",
        "summary": f"{label}: {articles} of {len(numbers)} articles changed, "
        f"{len(changed)} units in all ({_counts(changed)})."
        if changed
        else f"{label}: no changes.",
        "changed": changed,
        "unchanged": unchanged,
    }


def _in_order(original: dict[str, str], consolidated: dict[str, str]) -> list[str]:
    """Merge the units of both versions into one list in the Act's order.

    Input: {citation: text} for each version, each in the Act's order.
    Output: every citation once: the consolidated order, with each unit only the original
    has placed after the unit that comes before it in the original.
    Why: an inserted paragraph such as 6(1a) must sit between 6(1) and 6(2), and a deleted
    one where it used to be.
    """
    order = list(consolidated)
    previous = None
    for citation in original:
        if citation not in order:
            order.insert(order.index(previous) + 1 if previous else 0, citation)
        previous = citation
    return order


def _counts(changed: list[Changed]) -> str:
    """Count the changed units by kind of change.

    Input: the changed units.
    Output: such as "3 inserted, 1 amended".
    Why: the summary line says how much changed without the agent reading every unit.
    """
    kinds = [c["change"] for c in changed]
    order = ("inserted", "amended", "deleted", "moved elsewhere", "moved here")
    return ", ".join(f"{kinds.count(k)} {k}" for k in order if k in kinds)
