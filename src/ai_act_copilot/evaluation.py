"""Measure how often search puts the expected part of the Act near the top."""

import json
from collections.abc import Callable
from pathlib import Path

from ai_act_copilot.rag.search import search

QUESTIONS = Path("evaluation/retrieval_questions.json")
DEPTH = 20  # how far down the hits we look for the expected citation


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    """Read the evaluation questions.

    Input: a JSON file of objects with id, half ("tune" or "check"), question and expected.
    Output: the questions as a list of dicts, in file order.
    Why: the questions live in data, not code, so no search setting can be fitted to them.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def first_rank(hits: list[dict], expected: list[str]) -> int | None:
    """Find where the first expected part of the Act appears in a list of hits.

    Input: search hits, best first, and the citations that would answer the question.
    Output: the 1-based rank of the first hit whose citation or parent is expected; None if
    none is.
    Why: matching the parent lets a piece such as "Article 5(1), point (f)" count for
    "Article 5(1)"; either version counts, since the question does not name one.
    """
    for rank, hit in enumerate(hits, 1):
        if hit["citation"] in expected or hit["parent"] in expected:
            return rank
    return None


def score_retrieval(
    questions: list[dict], search_fn: Callable[..., list[dict]] = search, depth: int = DEPTH
) -> list[dict]:
    """Run every question through search and record where the expected answer lands.

    Input: the questions, the search function (rag.search by default) and how many hits to
    look at.
    Output: one result per question with id, half, question and rank (None if not found).
    Why: each question searches all chunks with no filter, the hardest case, so the score
    shows what a later search step really adds.
    """
    return [
        {key: q[key] for key in ("id", "half", "question")}
        | {"rank": first_rank(search_fn(q["question"], top_k=depth), q["expected"])}
        for q in questions
    ]


def summarise(results: list[dict], depth: int = DEPTH) -> dict[str, dict[str, int]]:
    """Count the results per half of the question set.

    Input: per-question results from score_retrieval and the depth they were scored at.
    Output: for each half, the number of questions and how many ranked first, in the top 5
    and within the depth.
    Why: settings are chosen on the "tune" half and judged on the "check" half, so a gain
    that only holds on the questions it was tuned on shows up as a gap between the two.
    """
    summary: dict[str, dict[str, int]] = {}
    for result in results:
        counts = summary.setdefault(
            result["half"], {"questions": 0, "top 1": 0, "top 5": 0, f"within {depth}": 0}
        )
        rank = result["rank"]
        counts["questions"] += 1
        counts["top 1"] += rank == 1
        counts["top 5"] += rank is not None and rank <= 5
        counts[f"within {depth}"] += rank is not None
    return summary


def main() -> None:
    """Print each question's rank and the summary for both halves.

    Input: none; reads the questions file and searches the index on disk.
    Output: a table (id | half | rank | question) and one summary line per half, on stdout.
    Why: one command gives the before and after numbers for each change to search.
    """
    results = score_retrieval(load_questions())
    for result in results:
        rank = result["rank"] or "-"
        print(f"{result['id']} | {result['half']:5} | {rank:>2} | {result['question']}")
    for half, counts in summarise(results).items():
        print(f"{half}: " + ", ".join(f"{name} {value}" for name, value in counts.items()))


if __name__ == "__main__":
    main()
