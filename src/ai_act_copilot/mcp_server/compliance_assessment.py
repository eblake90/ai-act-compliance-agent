"""The compliance assessment prompt: a ready-made request for a preliminary assessment."""

from typing import Annotated

from pydantic import Field

from ai_act_copilot.config import NOTICE
from ai_act_copilot.mcp_server.list_obligations import Role


def compliance_assessment(
    use_case_description: Annotated[
        str, Field(min_length=10, description="What the AI system does, in plain words.")
    ],
    role: Annotated[Role, Field(description="The organisation's role for the AI system.")],
    sector: Annotated[str, Field(description="The sector it is used in, if known.")] = "",
) -> str:
    """Write a request for a preliminary EU AI Act assessment of one AI use case.

    Input: the use case in plain words, the organisation's role and the sector (optional).
    Output: the request, naming the tools to call in order and the report to write.
    Why: an assessment follows the same steps every time; a template the user picks in their
    MCP client asks for all of them, so none is forgotten.
    """
    where = f" in the {sector} sector" if sector else ""
    return f"""\
Assess this AI use case under the EU AI Act, Regulation (EU) 2024/1689. We are the {role}.

Use case{where}: {use_case_description}

Use the tools in this order:
1. classify_use_case: choose the preliminary risk category from the provisions it returns.
2. list_obligations for the role "{role}" and that category.
3. application_timeline: say from when each obligation applies.
4. compare_versions for the deciding articles: say what the amendment changed, if anything.
5. get_article for the one or two provisions the answer turns on.

Write the report under these headings, citing each statement as \
[Article 6(2), consolidated]:
- Use case and assumptions
- Preliminary risk category and confidence
- Obligations of the {role}
- When they apply
- What the amendment changed
- Open questions

End with this line: {NOTICE}"""
