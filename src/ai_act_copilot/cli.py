"""The ai-act command."""

import argparse
import asyncio
import logging
import textwrap
from collections.abc import Callable

import uvicorn
from agent_framework import SupportsChatGetResponse

from ai_act_copilot.agent.copilot_agent import Conversation, chat_client, open_agent
from ai_act_copilot.config import NOTICE, VERSIONS, WEB_HOST
from ai_act_copilot.evaluation import retrieval_evaluation
from ai_act_copilot.evaluation.agent_evaluation import (
    BARE_RESULTS,
    RESULTS,
    all_conversations,
    bare_agent,
    hold_bare,
    run,
    save,
    summarise,
    wrong_key_facts,
)
from ai_act_copilot.evaluation.evaluation_report import write_report
from ai_act_copilot.ingestion.index import missing_index, run_ingestion
from ai_act_copilot.interface.web_chat import make_app
from ai_act_copilot.mcp_server import copilot_server
from ai_act_copilot.rag.answer import answer
from ai_act_copilot.rag.citations import paste_quotes, tag
from ai_act_copilot.rag.search import UNIT_TYPES

log = logging.getLogger(__name__)

PREVIEW_LINES = 4  # lines of cited text shown under each source; the result holds it all
QUIT = {"exit", "quit"}
# how a provision the agent shows word for word is set out in the terminal
QUOTE_FRAME = "\n--- {citation}, exact text ---\n{text}\n---"
WEB_PORT = 8000


def main(argv: list[str] | None = None) -> None:
    """Run the ai-act command given on the command line.

    Input: the command-line arguments (sys.argv when None), such as ["ingest"] or
    ["ask", "Is social scoring banned?", "--version", "consolidated"].
    Output: none; the command prints its result, and a failure exits with code 1.
    Why: one entry point sets up logging once and turns any error into a logged traceback
    and a non-zero exit code, so scripts and CI can tell that a run failed.
    """
    parser = argparse.ArgumentParser(prog="ai-act", description="EU AI Act compliance copilot.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="download the AI Act and build the search index")
    ask_parser = commands.add_parser("ask", help="answer one question from the Act's text")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--version", choices=list(VERSIONS), help="search one version only")
    ask_parser.add_argument("--type", choices=UNIT_TYPES, help="search one kind of unit only")
    ask_parser.add_argument("--number", help='search one article or annex only, such as "6"')
    commands.add_parser("serve", help="run the MCP server on stdin and stdout")
    commands.add_parser("chat", help="talk to the compliance agent")
    commands.add_parser("web", help="talk to the compliance agent in the browser")
    eval_parser = commands.add_parser("eval", help="score search and the agent on every set")
    eval_parser.add_argument("--bare", action="store_true", help="score the chat model alone")
    eval_parser.add_argument(
        "--report", action="store_true", help="only rewrite the report from the saved results"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for chatty in ("httpx2", "bm25s"):  # a line per web request and per keyword index build
        logging.getLogger(chatty).setLevel(logging.WARNING)
    # the chat marks a failed tool call itself and the audit log keeps its error; the framework
    # would also log each one, in the middle of the conversation
    logging.getLogger("agent_framework").setLevel(logging.CRITICAL)
    no_index_needed = args.command == "ingest" or getattr(args, "report", False)
    if not no_index_needed and (problem := missing_index()):
        raise SystemExit(f"ai-act {args.command}: {problem}")
    try:
        if args.command == "ingest":
            ingest()
        elif args.command == "ask":
            ask(args.question, args.version, args.type, args.number)
        elif args.command == "serve":
            copilot_server.main()
        elif args.command == "chat":
            chat()
        elif args.command == "web":
            web()
        elif args.command == "eval":
            report() if args.report else evaluate(args.bare)
    except Exception:
        log.exception("ai-act %s failed", args.command)
        raise SystemExit(1) from None


def ingest() -> None:
    """Build the search index and print, per version, what was stored and what was left out.

    Input: none.
    Output: none; prints two lines per version, such as
    "original: 932 chunks (623 article, 180 recital, 129 annex)" and
    "original: left out on purpose: citations (7), footnotes (58), ...".
    Why: the counts show at a glance that both versions were stored in full and that only
    text with no obligations in it was left out.
    """
    for version, (chunks, skipped) in run_ingestion().items():
        by_type = ", ".join(f"{count} {unit_type}" for unit_type, count in chunks.most_common())
        print(f"{version}: {chunks.total()} chunks ({by_type})")
        by_kind = ", ".join(f"{kind} ({count})" for kind, count in skipped.items())
        print(f"{version}: left out on purpose: {by_kind}")


def ask(question: str, version: str | None, unit_type: str | None, number: str | None) -> None:
    """Answer one question from the Act's text and print the answer with its sources.

    Input: the question and the optional search filters (version, unit type, number).
    Output: none; prints the AI notice, the answer, the tag of each source it cites with the
    start of the cited text, and any citation that was removed. Exits with code 1 and a
    one-line message if no LLM key is set.
    Why: one command shows the whole search-and-answer pipeline at work, and the tag and text
    under each claim let a reader check the answer against the Act's own words.
    """
    try:
        result = answer(question, version=version, unit_type=unit_type, number=number)
    except RuntimeError as error:  # a missing LLM key: a traceback would add nothing
        raise SystemExit(f"ai-act ask: {error}") from None
    print(f"{NOTICE}\n\n{result['answer']}")
    if result["sources"]:
        print("\nSources:")
        for source in result["sources"]:
            print(tag(source))
            print(preview(source["text"]))
    if result["dropped"]:
        print("\nDropped (not among the sources):")
        for citation in result["dropped"]:
            print(f"[{citation}]")


def chat(read: Callable[[str], str] = input) -> None:
    """Hold a conversation with the compliance agent in the terminal.

    Input: the function that reads the user's next message (input, or a stand-in in tests).
    Output: none; prints the AI notice once, then for each message the tool calls as they
    finish, the answer, its sources and any removed citation. "exit", "quit" or Ctrl-D ends
    the chat. Exits with code 1 and a one-line message if no LLM key is set.
    Why: the terminal shows the agent at work (which tools it chose, in which order and how
    long each took) and the Act's own text under every citation.
    """
    try:
        client = chat_client()
    except RuntimeError as error:  # a missing LLM key: a traceback would add nothing
        raise SystemExit(f"ai-act chat: {error}") from None
    print(NOTICE)
    asyncio.run(_converse(client, read))


async def _converse(client: SupportsChatGetResponse, read: Callable[[str], str]) -> None:
    """Run the chat loop on one agent and one conversation.

    Input: the chat model's client and the function that reads the user's messages.
    Output: none; prints each turn as chat() describes.
    Why: a failed turn (the model's service down, a timeout) is shown in one line and the
    conversation goes on; the audit log keeps its details.
    """
    async with open_agent(client) as agent:
        conversation = Conversation(agent, on_tool_call=show_call)
        while True:
            try:
                question = read("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            if question.lower() in QUIT:
                return
            if not question:
                continue
            try:
                show_turn(await conversation.ask(question))
            except Exception as error:  # noqa: BLE001 - the audit log keeps the details
                print(f"\nThat question failed ({type(error).__name__}). Please ask again.")


def show_call(call: dict) -> None:
    """Print one tool call on one line.

    Input: a tool call's record from the trace.
    Output: none; prints the tool, its inputs and its seconds, such as
    "  tool search_ai_act(query='chatbot transparency') 0.8 s", with "failed" when it failed.
    Why: the user sees which tools the agent chose, in which order, while it works.
    """
    arguments = ", ".join(f"{name}={value!r}" for name, value in call["arguments"].items())
    failed = " failed" if call["failed"] else ""
    print(
        f"  tool {call['tool']}({textwrap.shorten(arguments, 100)}) {call['seconds']:.1f} s{failed}"
    )


def show_turn(turn: dict) -> None:
    """Print the agent's answer, its sources and any citation the check removed.

    Input: a turn from Conversation.ask.
    Output: none; prints the answer, with the Act's exact text where it shows a provision,
    each source's tag with the start of its text, and the removed citations.
    Why: a reader can check every claim against the Act's own words, and sees what the check
    took out.
    """
    print(f"\nCopilot: {paste_quotes(turn['answer'], turn['sources'], QUOTE_FRAME)}")
    if turn["sources"]:
        print("\nSources:")
        for source in turn["sources"]:
            print(tag(source))
            print(preview(source["text"]))
    if turn["removed_citations"]:
        print("\nRemoved (no tool showed it, or the Act does not hold it):")
        for citation in turn["removed_citations"]:
            print(f"[{citation}]")


def web() -> None:
    """Serve the web chat on this computer until stopped with Ctrl-C.

    Input: none.
    Output: none; the chat is at http://127.0.0.1:8000. Exits with code 1 and a one-line
    message if no LLM key is set.
    Why: a chat page that looks like the chat apps people already use needs no training;
    it listens on this computer only (WEB_HOST), because it has no login. In a container
    WEB_HOST opens it to the host, which publishes it on its own 127.0.0.1 only.
    """
    try:
        client = chat_client()
    except RuntimeError as error:  # a missing LLM key: a traceback would add nothing
        raise SystemExit(f"ai-act web: {error}") from None
    print(f"Open http://127.0.0.1:{WEB_PORT} in your browser. Stop with Ctrl-C.")
    uvicorn.run(make_app(client), host=WEB_HOST, port=WEB_PORT, log_level="warning")


def evaluate(bare: bool) -> None:
    """Run every evaluation set: search alone first, then the agent's conversations.

    Input: whether to score the bare chat model (no tools) instead of the agent.
    Output: none; prints the retrieval table and summary, then one line per conversation as
    it finishes and a summary per half (tune, check and hard), saves every answer with its
    score to data/eval/ and writes the report once both runs are saved. Exits with code 1
    and a one-line message if no LLM key is set.
    Why: one command gives every number in the evaluation report: how well search finds
    the Act's text (no model, seconds), and the agent's numbers, or with --bare the same
    model's numbers without the tools. The hard set aims at the agent's weak spots; it has
    its own half, so its counts never mix with the others. It stops before calling the
    model if a key fact is not word for word in the Act.
    """
    try:
        client = chat_client()
    except RuntimeError as error:  # a missing LLM key: a traceback would add nothing
        raise SystemExit(f"ai-act eval: {error}") from None
    print("Retrieval: search alone, no model")
    retrieval_evaluation.main()
    print("\nThe model alone" if bare else "\nThe agent")
    conversations = all_conversations()
    wrong = wrong_key_facts(conversations)
    if wrong:
        raise SystemExit("ai-act eval: key facts not in the Act:\n" + "\n".join(wrong))
    results, turns = asyncio.run(_evaluate(client, conversations, bare))
    for half, counts in summarise(results).items():
        print(f"{half}: " + ", ".join(f"{name} {value}" for name, value in counts.items()))
    save(results, turns, BARE_RESULTS if bare else RESULTS)
    report()


def report() -> None:
    """Write the evaluation report from the saved results, without calling the model.

    Input: none.
    Output: none; prints the paths of the Markdown and PDF files, or what is still missing.
    Why: the agent and the model alone are run by two commands, so the first of them on a
    fresh clone cannot write the comparison yet, and says which command comes next.
    """
    try:
        print("Report: " + ", ".join(str(path) for path in write_report()))
    except RuntimeError as error:
        print(f"No report written: {error}.")


async def _evaluate(
    client: SupportsChatGetResponse, conversations: list[dict], bare: bool
) -> tuple[list[dict], list[list[dict]]]:
    """Run the conversations through the agent, or through the bare model.

    Input: the chat model's client, the conversations and whether to use the bare model.
    Output: the scores and each conversation's turns.
    Why: the agent needs the MCP server running for the whole run; the bare model needs none.
    """
    if bare:
        return await run(bare_agent(client), conversations, show_result, talk=hold_bare)
    async with open_agent(client) as agent:
        return await run(agent, conversations, show_result)


def show_result(result: dict) -> None:
    """Print one conversation's score on one line.

    Input: a score from agent_evaluation.score.
    Output: none; prints id, half, outcome, the two source and tool checks ("-" when not
    expected), key facts found out of all, tool calls, removed citations, seconds and tokens.
    Why: a long run shows progress, and a failed check is visible at once.
    """

    def mark(check: bool | None) -> str:
        """Write a check as yes, no or "-" when it does not apply."""
        return "-" if check is None else ("yes" if check else "no")

    outcome = "declined" if result["declined"] else "answered"
    facts = len(result["key_facts_found"]) + len(result["key_facts_missed"])
    print(
        f"{result['id']} {result['half']:5} {outcome:8} "
        f"{'right' if result['right_outcome'] else 'WRONG':5} | "
        f"cites expected {mark(result['cites_expected']):3} | "
        f"fitting tool {mark(result['fitting_tool']):3} | "
        f"key facts {len(result['key_facts_found'])}/{facts} | "
        f"{len(result['tools'])} tool calls | {len(result['removed'])} removed | "
        f"{result['seconds']} s | {result['tokens']} tokens"
    )


def preview(text: str, lines: int = PREVIEW_LINES) -> str:
    """Show the start of a cited text, indented under its tag.

    Input: the text and the number of lines to keep.
    Output: the text wrapped to 88 columns and indented by 4 spaces, cut after the given
    number of lines with an indented "…" line when there is more.
    Why: a whole article can run to hundreds of words; the start is enough to see what was
    cited, and the full text stays in the result for a reader that wants it.
    """
    wrapped = textwrap.wrap(text, width=88, initial_indent="    ", subsequent_indent="    ")
    return "\n".join(wrapped[:lines] + (["    …"] if len(wrapped) > lines else []))
