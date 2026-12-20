"""The trace: every tool call the agent makes, with inputs, output and latency, in order."""

from collections.abc import Awaitable, Callable
from time import perf_counter

from agent_framework import FunctionInvocationContext


class ToolTrace:
    """The tool calls of one conversation, in the order they ran."""

    def __init__(self, on_call: Callable[[dict], None] | None = None) -> None:
        """Start with no calls.

        Input: a function to call with each call's record once it finishes (optional).
        Output: none.
        Why: one trace per conversation, so each turn can pick out its own calls; the chat
        uses the function to show each call as it happens.
        """
        self.calls: list[dict] = []
        self.on_call = on_call

    async def record(
        self, context: FunctionInvocationContext, call_next: Callable[[], Awaitable[None]]
    ) -> None:
        """Run one tool call and keep its tool, inputs, output, latency and whether it failed.

        Input: the call the chat model asked for, and the function that carries it out.
        Output: none; the call is added to self.calls.
        Why: the framework passes every tool call through this function (a function
        middleware), so no call can be left out of the trace.
        """
        call = {"tool": context.function.name, "arguments": dict(context.arguments)}
        start = perf_counter()
        try:
            await call_next()
            call |= {"output": _text(context.result), "failed": False}
        except Exception as error:
            call |= {"output": str(error), "failed": True}
            raise
        finally:
            call["seconds"] = round(perf_counter() - start, 3)
            self.calls.append(call)
            if self.on_call:
                self.on_call(call)


def _text(result: object) -> str:
    """Return a tool result as the text the chat model was given.

    Input: what the framework holds after a tool call: a string or a list of content parts.
    Output: the text, parts joined by new lines.
    Why: the trace keeps exactly what the model read.
    """
    if isinstance(result, str):
        return result
    return "\n".join(part.text or "" for part in result or [])
