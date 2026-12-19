"""The classification tool: the provisions the agent needs to classify a use case."""

from typing import Annotated, Literal, TypedDict, get_args

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from ai_act_copilot.mcp_server.get_article import Article
from ai_act_copilot.rag.lookup import lookup

Category = Literal["prohibited", "high-risk", "transparency obligations", "minimal risk", "unclear"]
# The provisions that decide the category: the prohibited practices, the classification rules
# with the two annexes they point to, and the transparency duties. The agent reads all of them
# every time, so the result never depends on what a search happened to find.
DECIDING = ("Article 5", "Article 6", "Annex I", "Annex III", "Article 50")
VERSION = "consolidated"  # the text in force
NOTICE = "Preliminary classification by an AI system, for review by a lawyer; not legal advice."


class ClassificationBrief(TypedDict):
    use_case: str
    categories: list[str]
    provisions: list[Article]
    notice: str


def classify_use_case(
    use_case_description: Annotated[
        str,
        Field(min_length=10, max_length=2000, description="What the AI system does and for whom."),
    ],
    sector: Annotated[
        str | None, Field(max_length=100, description="The sector it is used in, such as banking.")
    ] = None,
) -> ClassificationBrief:
    """Give the agent the provisions that decide an AI use case's risk category.

    Input: a description of the use case and, if known, its sector.
    Output: the use case, the five categories (prohibited, high-risk, transparency
    obligations, minimal risk, unclear) and the full text of the provisions that decide
    between them: Articles 5, 6 and 50 and Annexes I and III of the consolidated text.
    Why: use it when the user describes an AI system and asks how the Act treats it, then
    give a preliminary category, confidence and the provisions it rests on. The tool calls
    no model, so the judgement is made by the agent, from the whole text of those provisions.
    """
    provisions = [lookup(label, VERSION) for label in DECIDING]
    if not all(provisions):
        raise ToolError("The index is missing a deciding provision: run `ai-act ingest` first.")
    return {
        "use_case": f"{use_case_description}\nSector: {sector or 'not stated'}",
        "categories": list(get_args(Category)),
        "provisions": provisions,
        "notice": NOTICE,
    }
