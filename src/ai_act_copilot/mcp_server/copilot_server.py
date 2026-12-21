"""The MCP server: the copilot's tools, table of contents and assessment prompt for any client."""

from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime
from inspect import cleandoc
from time import perf_counter
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, GetPromptResult

from ai_act_copilot.audit_log import log_mcp_call
from ai_act_copilot.mcp_server.application_timeline import application_timeline
from ai_act_copilot.mcp_server.classify_use_case import classify_use_case
from ai_act_copilot.mcp_server.compare_versions import compare_versions
from ai_act_copilot.mcp_server.compliance_assessment import compliance_assessment
from ai_act_copilot.mcp_server.get_article import get_article
from ai_act_copilot.mcp_server.list_obligations import list_obligations
from ai_act_copilot.mcp_server.search_ai_act import search_ai_act
from ai_act_copilot.mcp_server.search_research_papers import search_research_papers
from ai_act_copilot.mcp_server.table_of_contents import table_of_contents

INSTRUCTIONS = (
    "Tools over Regulation (EU) 2024/1689, the EU Artificial Intelligence Act, in two versions: "
    '"original" (as published in 2024) and "consolidated" (as amended). '
    "Every result carries the citation and version to quote."
)


class AuditedServer(MCPServer):
    """An MCP server that writes every tool call, resource read and prompt to the audit log."""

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
        work = super().call_tool(name, arguments, context)
        return await _audited(name, arguments, context, work, _tool_output)

    async def read_resource(self, uri: Any, context: Context | None = None) -> Any:
        """Read one resource and log it under "resources/read", like a tool call.

        Input: the resource's URI and the request's context (None when called directly).
        Output: the resource's contents.
        Why: the audit covers everything a client takes from the server, not only tool calls.
        """
        work = super().read_resource(uri, context)
        return await _audited("resources/read", {"uri": str(uri)}, context, work, _contents)

    async def get_prompt(
        self, name: str, arguments: dict[str, Any] | None = None, context: Context | None = None
    ) -> Any:
        """Fill in one prompt and log it under "prompts/get", like a tool call.

        Input: the prompt's name, its arguments and the request's context.
        Output: the filled-in prompt.
        Why: as for resources, the audit shows every prompt a client asked for.
        """
        work = super().get_prompt(name, arguments, context)
        logged = {"name": name, "arguments": arguments or {}}
        return await _audited("prompts/get", logged, context, work, _messages)


async def _audited(
    name: str,
    arguments: dict[str, Any],
    context: Context | None,
    work: Awaitable[Any],
    read: Callable[[Any], tuple[str, bool]],
) -> Any:
    """Run one request and write it to the audit log, whether it succeeds or fails.

    Input: the name to log (a tool, "resources/read" or "prompts/get"), the arguments, the
    request's context, the request still to run, and how to read its output and failure.
    Output: the request's result; an error is logged and raised again.
    Why: one place writes every row of mcp_calls, so tools, resources and prompts are logged
    the same way.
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
        result = await work
        text, failed = read(result)
        call |= {"output": text, "failed": failed}
    except Exception as error:
        call |= {"output": str(error.__cause__ or error), "failed": True}
        raise
    finally:
        call["seconds"] = round(perf_counter() - start, 3)
        log_mcp_call(call)
    return result


def _tool_output(result: CallToolResult) -> tuple[str, bool]:
    """Read a tool result's text and whether it failed.

    Input: the result of one tool call.
    Output: its text parts joined, and True if the tool reported an error.
    Why: a tool may answer with an error result instead of raising one.
    """
    return "\n".join(getattr(part, "text", "") for part in result.content), bool(result.is_error)


def _contents(contents: Iterable[Any]) -> tuple[str, bool]:
    """Read a resource's text.

    Input: the contents of one resource read.
    Output: its text parts joined, and False (a failed read raises instead).
    Why: the log stores text, as for tools.
    """
    return "\n".join(str(part.content) for part in contents), False


def _messages(prompt: GetPromptResult) -> tuple[str, bool]:
    """Read a filled-in prompt's text.

    Input: the prompt result.
    Output: its messages' text joined, and False (a failed prompt raises instead).
    Why: the log stores text, as for tools.
    """
    return "\n".join(getattr(m.content, "text", "") for m in prompt.messages), False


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
server.resource(
    "ai-act://contents/{version}",
    title="Table of contents",
    description="The chapters, sections, articles and annexes of one version of the Act "
    '("original" or "consolidated"), with their numbers and titles.',
    mime_type="application/json",
)(table_of_contents)
server.prompt(
    title="Compliance assessment",
    description="A preliminary EU AI Act assessment of one AI use case: risk category, the "
    "role's obligations, when they apply and what the amendment changed.",
)(compliance_assessment)


def main() -> None:
    """Run the server on stdin and stdout until the client disconnects.

    Input: none.
    Output: none; the server speaks the MCP protocol on stdout, so nothing else may print there.
    Why: over stdio an agent starts the server as a child process, with no port to open.
    """
    server.run("stdio")
