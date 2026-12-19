"""The MCP server that offers the copilot's tools to any MCP client."""

from inspect import cleandoc

from mcp.server.mcpserver import MCPServer

from ai_act_copilot.mcp_server.application_timeline import application_timeline
from ai_act_copilot.mcp_server.classify_use_case import classify_use_case
from ai_act_copilot.mcp_server.compare_versions import compare_versions
from ai_act_copilot.mcp_server.get_article import get_article
from ai_act_copilot.mcp_server.list_obligations import list_obligations
from ai_act_copilot.mcp_server.search_ai_act import search_ai_act
from ai_act_copilot.mcp_server.search_research_papers import search_research_papers

INSTRUCTIONS = (
    "Tools over Regulation (EU) 2024/1689, the EU Artificial Intelligence Act, in two versions: "
    '"original" (as published in 2024) and "consolidated" (as amended, the text in force). '
    "Every result carries the citation and version to quote."
)

# WARNING keeps the server quiet on stderr, which a stdio client may show to its user.
server = MCPServer("ai-act-copilot", instructions=INSTRUCTIONS, log_level="WARNING")
for tool in (
    search_ai_act,
    get_article,
    classify_use_case,
    list_obligations,
    compare_versions,
    application_timeline,
    search_research_papers,
):
    # A tool's docstring is the description the agent's model reads to choose it.
    server.add_tool(tool, description=cleandoc(tool.__doc__))


def main() -> None:
    """Run the server on stdin and stdout until the client disconnects.

    Input: none.
    Output: none; the server speaks the MCP protocol on stdout, so nothing else may print there.
    Why: over stdio an agent starts the server as a child process, with no port to open.
    """
    server.run("stdio")
