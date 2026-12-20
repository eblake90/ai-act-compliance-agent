"""The MCP server that offers the copilot's tools to any MCP client."""

from datetime import UTC, datetime
from inspect import cleandoc
from time import perf_counter
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult

from ai_act_copilot.audit_log import log_mcp_call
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


class AuditedServer(MCPServer):
    """An MCP server that writes every tool call it answers to the audit log."""

    async def call_tool(
        self, name: str, arguments: dict[str, Any], context: Context | None = None
    ) -> CallToolResult:
        """Answer one tool call and log it: client, tool, inputs, output, latency, failure.

        Input: the tool's name, its arguments and the request's context (None when called
        directly).
        Output: the tool's result; an error is logged and raised again, as before.
        Why: every request from any MCP client passes through this method, so no call can
        skip the log.
        """
        params = context.session.client_params if context else None
        call = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "client": params.client_info.name if params else None,
            "tool": name,
            "arguments": arguments,
        }
        start = perf_counter()
        try:
            result = await super().call_tool(name, arguments, context)
            text = "\n".join(getattr(part, "text", "") for part in result.content)
            call |= {"output": text, "failed": bool(result.is_error)}
        except Exception as error:
            call |= {"output": str(error.__cause__ or error), "failed": True}
            raise
        finally:
            call["seconds"] = round(perf_counter() - start, 3)
            log_mcp_call(call)
        return result


# WARNING keeps the server quiet on stderr, which a stdio client may show to its user.
server = AuditedServer("ai-act-copilot", instructions=INSTRUCTIONS, log_level="WARNING")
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
