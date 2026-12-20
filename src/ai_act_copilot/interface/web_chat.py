"""The web chat: a browser page that talks to the compliance agent, one conversation per chat."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from agent_framework import SupportsChatGetResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, StreamingResponse
from starlette.routing import Route

from ai_act_copilot.agent.copilot_agent import Conversation, chat_client, open_agent
from ai_act_copilot.config import NOTICE

PAGE = Path(__file__).with_name("chat_page.html")


def make_app(chat: SupportsChatGetResponse | None = None, server: object = None) -> Starlette:
    """Build the web app around one agent.

    Input: the chat model's client (the configured one if None) and an MCP client to use
    instead of starting `ai-act serve` (for tests).
    Output: a Starlette app with the page at "/" and the chat at "/chat".
    Why: one agent, so one MCP server, serves every chat; each chat keeps its own
    conversation, so follow-ups work per browser chat, and chats answer side by side.
    """

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        """Start the agent with the app and stop it, with its MCP server, on shutdown."""
        async with open_agent(chat or chat_client(), server) as agent:
            app.state.agent = agent
            app.state.conversations = {}  # chat id -> (Conversation, its lock)
            yield

    return Starlette(
        routes=[Route("/", page), Route("/chat", reply, methods=["POST"])], lifespan=lifespan
    )


async def page(request: Request) -> HTMLResponse:
    """Serve the chat page.

    Input: the browser's request.
    Output: the page, with the AI notice filled in.
    Why: the notice that the user is talking to an AI system comes from the app, not from
    the model, so it is always there.
    """
    return HTMLResponse(PAGE.read_text(encoding="utf-8").replace("{{NOTICE}}", NOTICE))


async def reply(request: Request) -> StreamingResponse:
    """Answer one message, sending each tool call as it finishes and then the turn.

    Input: JSON {"chat": an id the page made for this chat, "message": the user's text}.
    Output: a stream of JSON lines: {"tool": a tool call's record} for each call, then
    {"turn": the turn from Conversation.ask}, or {"error": a short message}.
    Why: the user sees which tools the agent is using while it works, as in any chat that
    shows its steps, and the answer only appears once its citations are checked.
    """
    body = await request.json()
    state = request.app.state
    if body["chat"] not in state.conversations:
        state.conversations[body["chat"]] = (Conversation(state.agent), asyncio.Lock())
    talk, one_at_a_time = state.conversations[body["chat"]]
    events: asyncio.Queue = asyncio.Queue()

    async def answer() -> None:
        """Run the turn and put its events on the queue, ending with None."""
        async with one_at_a_time:  # other chats run alongside; this chat waits its turn
            talk.trace.on_call = lambda call: events.put_nowait({"tool": call})
            try:
                events.put_nowait({"turn": await talk.ask(body["message"])})
            except Exception as error:  # noqa: BLE001 - the audit log keeps the details
                events.put_nowait({"error": f"That question failed ({type(error).__name__})."})
        events.put_nowait(None)

    async def stream() -> AsyncIterator[str]:
        """Send the queued events as JSON lines until the turn is done."""
        task = asyncio.create_task(answer())
        while (event := await events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"
        await task

    return StreamingResponse(stream(), media_type="application/x-ndjson")
