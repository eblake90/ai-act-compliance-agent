"""The article tool: the full text of one article or annex, found by its number."""

from typing import Annotated, TypedDict

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ai_act_copilot.config import VERSIONS
from ai_act_copilot.mcp_server.search_ai_act import Version
from ai_act_copilot.rag.lookup import lookup
from ai_act_copilot.rag.search import stored_number


class Article(TypedDict):
    citation: str
    version: str
    title: str
    amendment: str
    text: str
    source_url: str


def get_article(
    article_number: Annotated[
        str | None,
        Field(pattern=r"^\d{1,3}[a-zA-Z]?$", description='An article number, such as "6" or "4a".'),
    ] = None,
    annex_number: Annotated[
        str | None,
        Field(pattern=r"^([IVXivx]{1,5}|\d{1,2})$", description='An annex number, such as "III".'),
    ] = None,
    version: Annotated[
        Version, Field(description="The version to read; consolidated is the text in force.")
    ] = "consolidated",
) -> Article:
    """Return the full text of one article or one annex of the EU AI Act, by its number.

    Input: article_number or annex_number (one of them), and the version to read.
    Output: the article or annex with its title, amendment status, link and whole text, its
    paragraphs or points in the Act's order.
    Why: an exact lookup returns the whole article and nothing else, which a search cannot
    promise; use it whenever the user names an article or annex.
    """
    if bool(article_number) == bool(annex_number):
        raise ToolError("Give article_number or annex_number: one of them, not both.")
    if article_number:
        label = f"Article {article_number.lower()}"
    else:
        label = f"Annex {stored_number(annex_number, 'annex')}"
    found = lookup(label, version)
    if found:
        return found
    [other] = set(VERSIONS) - {version}
    if lookup(label, other):
        raise ToolError(f"{label} is not in the {version} version. It is in the {other} one.")
    raise ToolError(f"{label} is not in the EU AI Act.")
