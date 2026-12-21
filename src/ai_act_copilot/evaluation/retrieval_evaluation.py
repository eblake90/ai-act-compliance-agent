"""Measure how well search finds the Act's answer, and how its best score marks the rest."""

import json
from collections.abc import Callable
from pathlib import Path

from ai_act_copilot.rag.answer import DECLINE_BELOW
from ai_act_copilot.rag.search import search

QUESTIONS = Path("evaluation/test_questions/retrieval_questions.json")
RESULTS = Path("data/eval/retrieval_results.json")  # git-ignored, read by the report
DEPTH = 20  # how far down the hits we look for the expected citation


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    """Read the evaluation questions.

    Input: a JSON file of objects with id, half ("tune" or "check"), question and expected;
    an empty expected list marks a question the Act does not answer.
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
    Output: one result per question with id, half, question, rank (None if not found) and
    best, the score of the top hit (None if there are no hits).
    Why: each question searches all chunks with no filter, the hardest case, so the score
    shows what a later search step really adds; the best score is what a decline rule sees.
    """
    results = []
    for q in questions:
        hits = search_fn(q["question"], top_k=depth)
        results.append(
            {key: q[key] for key in ("id", "half", "question")}
            | {
                "rank": first_rank(hits, q["expected"]),
                "best": hits[0]["score"] if hits else None,
            }
        )
    return results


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


def score_gap(in_scope: list[dict], out_of_scope: list[dict]) -> dict[str, dict[str, float]]:
    """Compare the best scores of questions the Act answers with those it does not.

    Input: score_retrieval results for in-scope questions and for out-of-scope ones.
    Output: for each half, the lowest best score in scope, the highest out of scope and the
    gap (the first minus the second), each only where the half has the scores for it.
    Why: a decline rule needs a line between the two; a positive gap means a line inside it
    keeps every in-scope question and declines every other, a negative gap means no line can.
    """
    gap: dict[str, dict[str, float]] = {}
    for results, name, pick in (
        (in_scope, "lowest in scope", min),
        (out_of_scope, "highest out of scope", max),
    ):
        for result in results:
            if result["best"] is None:
                continue
            half = gap.setdefault(result["half"], {})
            half[name] = pick(half.get(name, result["best"]), result["best"])
    for half in gap.values():
        if len(half) == 2:
            half["gap"] = half["lowest in scope"] - half["highest out of scope"]
    return gap


def gate_counts(
    in_scope: list[dict], out_of_scope: list[dict], line: float = DECLINE_BELOW
) -> dict[str, dict[str, int]]:
    """Count the mistakes the decline line makes, per half.

    Input: score_retrieval results for in-scope and out-of-scope questions, and the line.
    Output: for each half, how many in-scope questions it would decline and how many
    out-of-scope ones it would let through to the chat model.
    Why: the line acts before the chat model is asked, so its mistakes can be counted
    offline, for free, each time search changes.
    """
    counts: dict[str, dict[str, int]] = {}
    for results, name, wrong in (
        (in_scope, "in scope declined", lambda best: best is None or best < line),
        (out_of_scope, "out of scope through", lambda best: best is not None and best >= line),
    ):
        for result in results:
            half = counts.setdefault(
                result["half"], {"in scope declined": 0, "out of scope through": 0}
            )
            half[name] += wrong(result["best"])
    return counts


def main() -> None:
    """Print each question's rank and the summary for both halves, and save the results.

    Input: none; reads the questions file and searches the index on disk.
    Output: a table (id | half | rank | best score | question), one summary line per half
    for the in-scope questions, the score gap and the decline line's mistakes per half, on
    stdout; the results per question go to RESULTS, for the evaluation report.
    Why: one command gives the before and after numbers for each change to search, and the
    numbers a decline line is set from.
    """
    questions = load_questions()
    results = score_retrieval([q for q in questions if q["expected"]])
    declined = score_retrieval([q for q in questions if not q["expected"]])
    for result in results + declined:
        rank = result["rank"] or "-"
        best = "-" if result["best"] is None else f"{result['best']:.2f}"
        row = [result["id"], f"{result['half']:5}", f"{rank:>2}", f"{best:>6}", result["question"]]
        print(" | ".join(row))
    for half, counts in summarise(results).items():
        print(f"{half}: " + ", ".join(f"{name} {value}" for name, value in counts.items()))
    for half, scores in score_gap(results, declined).items():
        print(f"{half} best scores: " + ", ".join(f"{k} {v:.2f}" for k, v in scores.items()))
    for half, counts in gate_counts(results, declined).items():
        line = ", ".join(f"{name} {value}" for name, value in counts.items())
        print(f"{half} at line {DECLINE_BELOW}: {line}")
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    saved = {"in_scope": results, "out_of_scope": declined}
    RESULTS.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
