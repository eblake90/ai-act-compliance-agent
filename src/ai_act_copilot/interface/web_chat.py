"""The web chat: a browser page that talks to the compliance agent, one conversation per chat."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from agent_framework import SupportsChatGetResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from ai_act_copilot.agent.copilot_agent import Conversation, chat_client, open_agent
from ai_act_copilot.audit_log import log_web_chat, session_turns, web_chats
from ai_act_copilot.config import NOTICE
from ai_act_copilot.evaluation import agent_evaluation

PAGE = Path(__file__).with_name("chat_page.html")
TITLE_LENGTH = 40  # characters of the first message that name a chat in the list
SHOWN_OUTPUT = 2000  # characters of a tool's output sent back with a saved chat


def make_app(chat: SupportsChatGetResponse | None = None, server: object = None) -> Starlette:
    """Build the web app around one agent.

    Input: the chat model's client (the configured one if None) and an MCP client to use
    instead of starting `ai-act serve` (for tests).
    Output: a Starlette app with the page at "/", the chat at "/chat", the saved chats at
    "/chats" and "/chats/{chat}", and the evaluation's conversations at "/evaluation" and
    "/evaluation/{run}/{id}".
    Why: one agent, so one MCP server, serves every chat; each chat keeps its own
    conversation, so follow-ups work per browser chat, and chats answer side by side.
    """

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        """Start the agent with the app and stop it, with its MCP server, on shutdown."""
        async with open_agent(chat or chat_client(), server) as agent:
            app.state.agent = agent
            app.state.conversations = {}  # chat id -> (Conversation, its lock)
            app.state.answering = {}  # chat id -> the question being answered, its calls so far
            app.state.turns = set()  # the running turns, held until they finish
            yield

    return Starlette(
        routes=[
            Route("/", page),
            Route("/chat", reply, methods=["POST"]),
            Route("/chats", chat_list),
            Route("/chats/{chat}", saved_chat),
            Route("/evaluation", evaluation_list),
            Route("/evaluation/{run}/{id}", evaluation_chat),
        ],
        lifespan=lifespan,
    )


async def page(request: Request) -> HTMLResponse:
    """Serve the chat page.

    Input: the browser's request.
    Output: the page, with the AI notice filled in.
    Why: the notice that the user is talking to an AI system comes from the app, not from
    the model, so it is always there.
    """
    return HTMLResponse(PAGE.read_text(encoding="utf-8").replace("{{NOTICE}}", NOTICE))


async def chat_list(request: Request) -> JSONResponse:
    """List the saved chats, the newest first.

    Input: the browser's request.
    Output: JSON list of {"id", "time", "title"}.
    Why: the sidebar shows every chat after a refresh or a restart, not only this tab's.
    """
    return JSONResponse(web_chats())


async def saved_chat(request: Request) -> JSONResponse:
    """Send back one chat's turns as the audit log holds them.

    Input: the browser's request, with the chat's id in the path.
    Output: JSON list of turns (see audit_log.session_turns), each tool output cut to
    SHOWN_OUTPUT characters. A question still being answered comes last, as
    {"question", "answering": true, "tool_calls": the calls so far}.
    Why: the page draws a reopened chat as it looked, with its tools, answers and sources,
    and a chat opened while it answers shows its question until the answer is ready; the
    page shows only the start of a tool's output, so the rest is not sent.
    """
    chat = request.path_params["chat"]
    turns = session_turns(chat)
    if pending := request.app.state.answering.get(chat):
        turns.append(pending | {"answering": True, "tool_calls": list(pending["tool_calls"])})
    return JSONResponse([_shorten(turn) for turn in turns])


def _shorten(turn: dict) -> dict:
    """Cut each tool output of a turn to SHOWN_OUTPUT characters, the part the page shows.

    Input: a saved turn.
    Output: a copy of the turn with shorter tool outputs.
    Why: a tool can return a whole chapter, which the page would load without showing it.
    """
    calls = [
        call | {"output": call.get("output", "")[:SHOWN_OUTPUT]} for call in turn["tool_calls"]
    ]
    return turn | {"tool_calls": calls}


def _evaluation(run: str) -> list[dict]:
    """Read the saved results of one evaluation run.

    Input: the run, "agent" or "alone".
    Output: its results; [] for another name or when nothing is saved.
    Why: a fresh clone has no runs yet, and its chat page must still open.
    """
    paths = {"agent": agent_evaluation.RESULTS, "alone": agent_evaluation.BARE_RESULTS}
    path = paths.get(run)
    return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else []


async def evaluation_list(request: Request) -> JSONResponse:
    """List the conversations of the saved evaluation runs.

    Input: the browser's request.
    Output: JSON {"agent": [...], "alone": [...]}, each a list of {"id", "title", "right"};
    "right" is whether the outcome was scored right.
    Why: a reader can review what was really answered, not only the scores.
    """
    return JSONResponse(
        {
            run: [
                {
                    "id": result["id"],
                    "title": f"{result['id']} {result['turns'][0]['question']}",
                    "right": result["right_outcome"],
                }
                for result in _evaluation(run)
            ]
            for run in ("agent", "alone")
        }
    )


async def evaluation_chat(request: Request) -> JSONResponse:
    """Send back one evaluated conversation with its score.

    Input: the browser's request, with the run ("agent" or "alone") and the id in the path.
    Output: JSON {"score": the checks, "turns": as saved_chat sends them}; 404 if unknown.
    Why: it is read from the result files, so it is the very answer the report scored.
    """
    run, wanted = request.path_params["run"], request.path_params["id"]
    for result in _evaluation(run):
        if result["id"] == wanted:
            turns = [_shorten(turn) for turn in result.pop("turns")]
            return JSONResponse({"score": result, "turns": turns})
    return JSONResponse({"error": "unknown conversation"}, status_code=404)


async def reply(request: Request) -> StreamingResponse:
    """Answer one message, sending each tool call as it finishes and then the turn.

    Input: JSON {"chat": an id the page made for this chat, "message": the user's text}.
    Output: a stream of JSON lines: {"tool": a tool call's record} for each call, then
    {"turn": the turn from Conversation.ask}, or {"error": a short message}.
    Why: the user sees which tools the agent is using while it works, as in any chat that
    shows its steps, and the answer only appears once its citations are checked. The chat's
    id is its session id in the audit log; a chat this app has not seen since it started is
    noted as a web chat and carried on from its saved turns, if it has any. The turn runs on
    its own, so it finishes and is logged even if the page is closed or refreshed.
    """
    body = await request.json()
    state, chat = request.app.state, body["chat"]
    if chat not in state.conversations:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        log_web_chat(chat, now, body["message"].strip()[:TITLE_LENGTH])
        talk = Conversation(state.agent, session_id=chat, earlier=session_turns(chat))
        state.conversations[chat] = (talk, asyncio.Lock())
    talk, one_at_a_time = state.conversations[chat]
    events: asyncio.Queue = asyncio.Queue()

    async def answer() -> None:
        """Run the turn and put its events on the queue, ending with None."""
        async with one_at_a_time:  # other chats run alongside; this chat waits its turn
            pending = {"question": body["message"], "tool_calls": []}
            state.answering[chat] = pending

            def on_call(call: dict) -> None:
                pending["tool_calls"].append(call)
                events.put_nowait({"tool": call})

            talk.trace.on_call = on_call
            try:
                events.put_nowait({"turn": await talk.ask(body["message"])})
            except Exception as error:  # noqa: BLE001 - the audit log keeps the details
                events.put_nowait({"error": f"That question failed ({type(error).__name__})."})
            finally:
                state.answering.pop(chat, None)
        events.put_nowait(None)

    turn = asyncio.create_task(answer())
    state.turns.add(turn)  # the loop holds tasks weakly; a closed page must not drop this one
    turn.add_done_callback(state.turns.discard)

    async def stream() -> AsyncIterator[str]:
        """Send the queued events as JSON lines until the turn is done."""
        while (event := await events.get()) is not None:
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")
