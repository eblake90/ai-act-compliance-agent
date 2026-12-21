"""The article tool: the full text of one article or annex, found by its number."""

from typing import Annotated, TypedDict

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ai_act_copilot.config import VERSIONS
from ai_act_copilot.mcp_server.search_ai_act import Version
from ai_act_copilot.rag.lookup import lookup
from ai_act_copilot.rag.search import stored_number

ArticleNumber = Annotated[
    str | None,
    Field(pattern=r"^\d{1,3}[a-zA-Z]?$", description='An article number, such as "6" or "4a".'),
]
AnnexNumber = Annotated[
    str | None,
    Field(pattern=r"^([IVXivx]{1,5}|\d{1,2})$", description='An annex number, such as "III".'),
]


class Article(TypedDict):
    citation: str
    version: str
    title: str
    amendment: str
    located_in: str
    text: str
    source_url: str


def get_article(
    article_number: ArticleNumber = None,
    annex_number: AnnexNumber = None,
    version: Annotated[
        Version, Field(description="The version to read; consolidated is the amended text.")
    ] = "consolidated",
) -> Article:
    """Return the full text of one article or one annex of the EU AI Act, by its number.

    Input: article_number or annex_number (one of them), and the version to read.
    Output: the article or annex with its title, amendment status, chapter and section (for
    an article), link and whole text, its paragraphs or points in the Act's order.
    Why: an exact lookup returns the whole article and nothing else, which a search cannot
    promise; use it whenever the user names an article or annex.
    """
    label = unit_label(article_number, annex_number)
    found = lookup(label, version)
    if found:
        return found
    [other] = set(VERSIONS) - {version}
    if lookup(label, other):
        raise ToolError(f"{label} is not in the {version} version. It is in the {other} one.")
    raise ToolError(f"{label} is not in the EU AI Act.")


def unit_label(article_number: str | None, annex_number: str | None) -> str:
    """Name the article or annex a tool was asked for, as the index stores it.

    Input: an article number or an annex number (exactly one of them).
    Output: the label, such as "Article 4a" or "Annex III" (an annex "3" or "iii" becomes
    "III").
    Why: every tool that takes an article or annex number reads it the same way.
    """
    if bool(article_number) == bool(annex_number):
        raise ToolError("Give article_number or annex_number: one of them, not both.")
    if article_number:
        return f"Article {article_number.lower()}"
    return f"Annex {stored_number(annex_number, 'annex')}"
