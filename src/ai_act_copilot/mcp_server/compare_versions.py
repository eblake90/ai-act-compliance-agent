"""The version tool: what changed in one article or annex between the two versions."""

from typing import Literal, TypedDict

from mcp.server.mcpserver.exceptions import ToolError

from ai_act_copilot.mcp_server.get_article import AnnexNumber, ArticleNumber, unit_label
from ai_act_copilot.rag.lookup import units

Change = Literal["amended", "inserted", "deleted"]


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
    article_number: ArticleNumber = None, annex_number: AnnexNumber = None
) -> Comparison:
    """Show what changed in one article or annex between the original Act and today's text.

    Input: article_number or annex_number (one of them).
    Output: a one-line summary, each changed paragraph or point with its change (amended,
    inserted or deleted) and both wordings (empty where a version lacks it), and the
    citations of the units that did not change.
    Why: the original Regulation (EU) 2024/1689 has since been amended; use this when the
    user asks what changed, or whether a rule they know still reads the same.
    """
    label = unit_label(article_number, annex_number)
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
    return {
        "citation": label,
        "summary": _summary(label, changed, len(changed) + len(unchanged)),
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


def _summary(label: str, changed: list[Changed], total: int) -> str:
    """Say in one line how much of the article or annex changed.

    Input: the label, the changed units and the number of units in both versions.
    Output: such as "Article 6: 4 of 12 units changed (3 inserted, 1 amended)." or
    "Article 1: no changes."
    Why: the agent can answer "did it change?" without reading every unit.
    """
    if not changed:
        return f"{label}: no changes."
    kinds = [c["change"] for c in changed]
    counts = ", ".join(
        f"{kinds.count(k)} {k}" for k in ("inserted", "amended", "deleted") if k in kinds
    )
    return f"{label}: {len(changed)} of {total} units changed ({counts})."
