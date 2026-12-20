"""The version tool: what changed in one article, annex or chapter between the two versions."""

from typing import Annotated, Literal, TypedDict

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ai_act_copilot.mcp_server.get_article import AnnexNumber, ArticleNumber, unit_label
from ai_act_copilot.rag.lookup import chapter_articles, units
from ai_act_copilot.rag.rewrite import roman

Change = Literal["amended", "inserted", "deleted"]
ChapterNumber = Annotated[
    str | None,
    Field(pattern=r"^([IVXivx]{1,5}|\d{1,2})$", description='A chapter number, such as "III".'),
]


class Changed(TypedDict):
    citation: str
    change: Change
    original: str
    consolidated: str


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
    inserted or deleted) and both wordings (empty where a version lacks it), and what did not
    change: the units of the article or annex, or the articles of the chapter.
    Why: the original Regulation (EU) 2024/1689 has since been amended; use this when the
    user asks what changed, or whether a rule they know still reads the same. Pass
    chapter_number when the question covers a whole chapter, so that no changed article is
    missed.
    """
    if len([n for n in (article_number, annex_number, chapter_number) if n]) != 1:
        raise ToolError("Give article_number, annex_number or chapter_number: one of them.")
    if chapter_number:
        return _compare_chapter(roman(chapter_number).upper())
    return _compare(unit_label(article_number, annex_number))


def _compare(label: str) -> Comparison:
    """Compare one article or annex unit by unit.

    Input: the label, such as "Article 6" or "Annex III".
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
        else:
            change = "inserted" if not before else "deleted" if not after else "amended"
            changed.append(
                {"citation": citation, "change": change, "original": before, "consolidated": after}
            )
    total = len(changed) + len(unchanged)
    return {
        "citation": label,
        "summary": f"{label}: {len(changed)} of {total} units changed ({_counts(changed)})."
        if changed
        else f"{label}: no changes.",
        "changed": changed,
        "unchanged": unchanged,
    }


def _compare_chapter(number: str) -> Comparison:
    """Compare every article of one chapter.

    Input: the chapter number as the Act writes it, such as "III".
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
        comparison = _compare(f"Article {article}")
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
    return ", ".join(
        f"{kinds.count(k)} {k}" for k in ("inserted", "amended", "deleted") if k in kinds
    )
