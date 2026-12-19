"""The ai-act command."""

import argparse
import logging
import textwrap

from ai_act_copilot.config import VERSIONS
from ai_act_copilot.ingestion.index import run_ingestion
from ai_act_copilot.mcp_server import copilot_server
from ai_act_copilot.rag.answer import answer
from ai_act_copilot.rag.citations import tag
from ai_act_copilot.rag.search import UNIT_TYPES

log = logging.getLogger(__name__)

# Shown before any generated text, so the reader knows it comes from an AI system.
NOTICE = "AI assistant for the EU AI Act. Answers are preliminary and not legal advice."
PREVIEW_LINES = 4  # lines of cited text shown under each source; the result holds it all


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
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for chatty in ("httpx2", "bm25s"):  # a line per web request and per keyword index build
        logging.getLogger(chatty).setLevel(logging.WARNING)
    try:
        if args.command == "ingest":
            ingest()
        elif args.command == "ask":
            ask(args.question, args.version, args.type, args.number)
        elif args.command == "serve":
            copilot_server.main()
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
