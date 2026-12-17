"""The ai-act command."""

import argparse
import logging

from ai_act_copilot.ingestion.index import run_ingestion

log = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    """Run the ai-act command given on the command line.

    Input: the command-line arguments (sys.argv when None), such as ["ingest"].
    Output: none; the command prints its result, and a failure exits with code 1.
    Why: one entry point sets up logging once and turns any error into a logged traceback
    and a non-zero exit code, so scripts and CI can tell that a run failed.
    """
    parser = argparse.ArgumentParser(prog="ai-act", description="EU AI Act compliance copilot.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="download the AI Act and build the search index")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        if args.command == "ingest":
            ingest()
    except Exception:
        log.exception("ai-act %s failed", args.command)
        raise SystemExit(1) from None


def ingest() -> None:
    """Build the search index and print how many chunks each version produced.

    Input: none.
    Output: none; prints one line per version, such as
    "original: 932 chunks (623 article, 180 recital, 129 annex)".
    Why: the counts show at a glance that both versions were parsed and stored in full.
    """
    for version, counts in run_ingestion().items():
        by_type = ", ".join(f"{count} {unit_type}" for unit_type, count in counts.most_common())
        print(f"{version}: {counts.total()} chunks ({by_type})")
