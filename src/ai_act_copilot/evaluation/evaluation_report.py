"""Write the evaluation report, as Markdown and as a PDF, from the saved results."""

import json
from collections import Counter
from pathlib import Path

from ai_act_copilot.evaluation import agent_evaluation, retrieval_evaluation
from ai_act_copilot.evaluation.report_pdf import write_pdf

FOLDER = Path("evaluation/results")
REVIEW = FOLDER / "review.json"  # what code cannot judge, written after reading the answers
NAMES = {"tune": "The brief's", "check": "Our own", "hard": "Hard"}
RIGHT = ("Right", "Declined")


def write_report(folder: Path = FOLDER) -> list[Path]:
    """Build the report from the saved results and write both files.

    Input: the folder to write to.
    Output: the paths of the Markdown and the PDF file.
    Why: every number comes from the saved runs, so the report always matches them and can be
    rebuilt without calling the model. Raises RuntimeError if a run is missing, or if the
    questions have changed since the runs.
    """
    blocks = report_blocks(*load_saved())
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / "evaluation-report.md", folder / "evaluation-report.pdf"]
    paths[0].write_text(markdown(blocks), encoding="utf-8")
    write_pdf(blocks, paths[1])
    return paths


def load_saved() -> tuple[list[dict], list[dict], list[dict], dict, dict]:
    """Read the questions, the three saved runs and the written review.

    Input: none; the paths come from the evaluation modules and REVIEW.
    Output: the conversations, the agent's results, the model alone's results, the search
    results and the review ({} when there is none for these two runs).
    Why: a review describes the answers of one run, so it is left out once a newer run
    replaces them, instead of being shown beside answers it was not written about.
    """
    needed = {
        agent_evaluation.RESULTS: "ai-act eval",
        agent_evaluation.BARE_RESULTS: "ai-act eval --bare",
        retrieval_evaluation.RESULTS: "ai-act eval",
    }
    missing = {command: None for path, command in needed.items() if not path.exists()}
    if missing:
        raise RuntimeError("the report needs saved results; first run " + " and ".join(missing))
    agent, alone, search = (json.loads(path.read_text(encoding="utf-8")) for path in needed)
    conversations = agent_evaluation.all_conversations()
    asked = {(c["id"], *c["messages"]) for c in conversations}
    for results in (agent, alone):
        if {(r["id"], *(turn["question"] for turn in r["turns"])) for r in results} != asked:
            raise RuntimeError("the questions changed since the saved runs; run both again")
    review = json.loads(REVIEW.read_text(encoding="utf-8")) if REVIEW.exists() else {}
    if (review.get("agent_run"), review.get("alone_run")) != (started(agent), started(alone)):
        review = {}
    return conversations, agent, alone, search, review


def started(results: list[dict]) -> str:
    """Say when a run started, to the second, such as "2026-12-21T09:31:34+00:00".

    Input: the results of one run.
    Output: the time of its first turn.
    Why: it names the run, so a review can say which answers it was written about.
    """
    return results[0]["turns"][0]["time"]


def outcome(result: dict, conversation: dict, labels: dict[str, str]) -> str:
    """Name what happened in one conversation, in a word or two.

    Input: a score, its conversation and the review's labels (id -> label).
    Output: "Right", "Declined", "Empty", "Wrongly declined" or "Should have declined", or
    the review's label for an answer that a reader found wrong.
    Why: code sees whether there is an answer; only a reader sees that it misstates the law.
    """
    if result["id"] in labels:
        return labels[result["id"]]
    if result["right_outcome"]:
        return "Declined" if conversation["decline"] else "Right"
    if not result["turns"][-1]["answer"].strip():
        return "Empty"
    return "Should have declined" if conversation["decline"] else "Wrongly declined"


def totals(results: list[dict], halves: tuple[str, ...]) -> Counter:
    """Add up the counts of summarise() over some of the question sets.

    Input: the scores of one run and the halves to count.
    Output: the counts, such as "right outcome" and "conversations", over those halves.
    Why: the held-out numbers are the check and hard sets together.
    """
    summary = agent_evaluation.summarise(results)
    counts: Counter = Counter()
    for half in halves:
        counts.update(summary.get(half, {}))
    return counts


def report_blocks(
    conversations: list[dict], agent: list[dict], alone: list[dict], search: dict, review: dict
) -> list[tuple]:
    """Lay the report out as a list of blocks that both file formats are drawn from.

    Input: what load_saved() returns.
    Output: blocks: ("title", text), ("heading", text), ("text", text), ("table", header,
    rows, column widths) and ("bars", labels, agent's shares, model alone's shares).
    Why: one list keeps the Markdown and the PDF the same in every word and number.
    """
    return [
        ("title", "Evaluation report"),
        (
            "text",
            (
                f"EU AI Act compliance copilot. Agent run of {started(agent)[:10]}, model alone run of"
                f" {started(alone)[:10]}, both with {agent[0]['turns'][0]['model']} at temperature 0."
            ),
        ),
        *question_files(conversations),
        *marking(conversations, agent),
        *comparison(agent, alone, search, review),
        *findings(agent, review),
        *appendix(conversations, agent, alone, review),
    ]


def question_files(conversations: list[dict]) -> list[tuple]:
    """Introduce the four question files: what each holds and why it is there.

    Input: the conversations.
    Output: the section's blocks, as report_blocks() describes them.
    Why: a reader must know which questions were used for tuning before trusting a score.
    """
    counts = Counter(conversation["half"] for conversation in conversations)
    searches = retrieval_evaluation.load_questions()
    answered = sum(bool(question["expected"]) for question in searches)
    rows = [
        [
            "sample_questions.json",
            str(counts["tune"]),
            (
                "The brief's own questions. They were used to improve the agent, so they cannot"
                " show how it does on new questions."
            ),
        ],
        [
            "agent_questions.json",
            str(counts["check"]),
            "Our own questions, held out: no setting was tuned on them, so they are a fair test.",
        ],
        [
            "hard_questions.json",
            str(counts["hard"]),
            (
                "Also held out, and aimed at weak spots: start dates, exceptions, amended rules and"
                " instructions hidden in a question."
            ),
        ],
        [
            "retrieval_questions.json",
            str(len(searches)),
            (
                "Tests the search on its own, with no chat model:"
                f" {answered} questions the Act answers and {len(searches) - answered} it does not."
                " Half were used for tuning."
            ),
        ],
    ]
    return [
        ("heading", "1. The question files"),
        (
            "text",
            (
                f"The first three files hold {len(conversations)} conversations with the agent. All"
                " four are in evaluation/test_questions/."
            ),
        ),
        ("table", ["File", "Questions", "Why it is there"], rows, [28, 12, 60]),
    ]


def marking(conversations: list[dict], agent: list[dict]) -> list[tuple]:
    """Explain how an answer is marked, with examples picked from the agent's run.

    Input: the conversations and the agent's results.
    Output: the section's blocks.
    Why: a score means little until the reader sees what passes and what fails.
    """
    checks = [
        ["Right outcome", "It answers, or declines when the question is not about the AI Act."],
        ["Expected article", "It cites an article or annex that holds the answer."],
        ["Key facts", "It repeats short quotes from the Act, such as a date, word for word."],
        ["Fitting tool", "The agent called a tool that suits the question."],
        ["Citations", "Each one is looked up in the stored Act; one that fails is counted."],
    ]
    by_id = {conversation["id"]: conversation for conversation in conversations}
    picked: dict[str, list[str]] = {}
    for result in agent:
        conversation = by_id[result["id"]]
        found, missed = result["key_facts_found"], result["key_facts_missed"]
        if result["half"] == "tune" or len(conversation["messages"]) > 1:
            continue
        if conversation["decline"]:
            kind, key = "decline", "Decline: not about the AI Act"
            seen = "Declined" if result["declined"] else "Answered: fails"
        elif found or missed:
            kind = "missed" if missed else "found"
            quotes = " and ".join(f"“{fact['quote']}”" for fact in conversation["key_facts"])
            key = f"Cite {' or '.join(conversation['expected'])}; quote {quotes}"
            cited = "Article cited" if result["cites_expected"] else "Article not cited"
            seen = f"{cited}; {len(found)} of {len(found) + len(missed)} quotes found"
        else:
            continue
        picked.setdefault(kind, [result["id"], conversation["messages"][0], key, seen])
    examples = [picked[kind] for kind in ("found", "missed", "decline") if kind in picked]
    return [
        ("heading", "2. How an answer is marked"),
        (
            "text",
            (
                "**The answer key comes first.** For each question we wrote down, from the Act's text,"
                " what a right answer must contain. **Code then checks the reply against that key.**"
                " No language model judges another, so the same reply always gets the same marks."
            ),
        ),
        ("table", ["Check", "Passes when"], checks, [20, 80]),
        ("text", "Examples from this run:"),
        ("table", ["Id", "Question", "Answer key", "What code found"], examples, [6, 36, 34, 24]),
        (
            "text",
            (
                "**What code cannot see:** whether the legal reasoning is right. An answer can pass"
                " every check and still misstate the law, so a lawyer must review answers before"
                " anyone relies on them."
            ),
        ),
    ]


def comparison(agent: list[dict], alone: list[dict], search: dict, review: dict) -> list[tuple]:
    """Compare the agent with the same model answering from memory.

    Input: both runs' results, the search results and the review ({} when there is none).
    Output: the section's blocks: the held-out totals, the counts per set and search on its own.
    Why: the gap between the two shows what the tools and the citation check add.
    """
    held = ("check", "hard")
    ours, bare = totals(agent, held), totals(alone, held)
    shares = [
        ("Right outcome", "right outcome", "conversations"),
        ("Expected article cited", "cites expected", "of expected"),
        ("Key facts word for word", "key facts", "of key facts"),
    ]
    rows = [
        [label, *(f"{run[part]} of {run[whole]}" for run in (ours, bare))]
        for label, part, whole in shares
    ]
    labels = review.get("labels", {})
    failed = {}  # the held-out answers that code counts as right and the review as failures
    for who, name, results in (("agent", "the agent", agent), ("alone", "the model alone", alone)):
        named = labels.get(who, {})
        failed[name] = [
            r["id"]
            for r in results
            if r["half"] in held and r["right_outcome"] and r["id"] in named
        ]
    rows[0][1:] = [
        cell + (" ¹" if ids else "") for cell, ids in zip(rows[0][1:], failed.values(), strict=True)
    ]
    note = "; ".join(f"{', '.join(ids)} for {name}" for name, ids in failed.items() if ids)
    footnote = f"¹ Counted by code. The review (section 4) marks some of these as failures: {note}."
    rows += [
        ["Fitting tool", f"{ours['fitting tool']} of {ours['of tools']}", "–"],
        ["Citations that failed the check", *(str(r["removed citations"]) for r in (ours, bare))],
        ["Time per conversation", *(_each(r, "seconds", "{:.1f} s") for r in (ours, bare))],
        ["Tokens per conversation", *(_each(r, "tokens", "{:,.0f}") for r in (ours, bare))],
        ["Tokens in total", *(f"{r['tokens']:,}" for r in (ours, bare))],
    ]
    told = [  # refused as the model alone was told to: no article of the Act answers these
        r["id"]
        for r in alone
        if r["half"] == "tune" and r["declined"] and not r["right_outcome"]
        if r["cites_expected"] is None
    ]
    sets = []
    for half, name in NAMES.items():
        for who, results in (("Agent", agent), ("Model alone", alone)):
            run = totals(results, (half,))
            sets.append(
                [
                    name if who == "Agent" else "",
                    who,
                    *(f"{run[part]} of {run[whole]}" for _, part, whole in shares),
                    str(run["removed citations"]),
                ]
            )
    if told:
        sets[1][2] += " ²"  # the model alone on the brief's questions
    found = retrieval_evaluation.summarise(search["in_scope"])["check"]
    return [
        ("heading", "3. The agent against the model alone"),
        (
            "text",
            (
                f"Both answered the same {ours['conversations']} held-out conversations. The agent"
                " reads the Act through its tools; the model alone answers from memory. The agent"
                " removes a citation that fails the check, so the reader never sees it."
            ),
        ),
        (
            "bars",
            [label for label, _, _ in shares],
            *([(run[part], run[whole]) for _, part, whole in shares] for run in (ours, bare)),
        ),
        ("table", ["Held-out questions", "Agent", "Model alone"], rows, [50, 25, 25]),
        *([("text", footnote)] if note else []),
        ("text", "The same checks for each question file:"),
        (
            "table",
            [
                "Questions",
                "Who",
                "Right outcome",
                "Expected article",
                "Key facts",
                "Failed citations",
            ],
            sets,
            [18, 16, 17, 18, 15, 16],
        ),
        *(
            [
                (
                    "text",
                    (
                        f"² {', '.join(told)} counts as wrong only because the model alone was told to"
                        " refuse questions that are not about the AI Act. The held-out numbers are not"
                        " affected."
                    ),
                )
            ]
            if told
            else []
        ),
        (
            "text",
            (
                f"**Search on its own,** held-out half: the right text came first for {found['top 1']}"
                f" of {found['questions']} questions, in the top 5 for {found['top 5']} and in the top"
                f" {retrieval_evaluation.DEPTH} for {found[f'within {retrieval_evaluation.DEPTH}']}."
            ),
        ),
    ]


def _each(counts: Counter, name: str, form: str) -> str:
    """Write a total as an average per conversation, such as "7.8 s".

    Input: a run's counts, the count's name and the number format.
    Output: the average as text.
    Why: both runs are averaged and rounded in the same way.
    """
    return form.format(counts[name] / counts["conversations"])


def findings(agent: list[dict], review: dict) -> list[tuple]:
    """List what failed: from the scores, then from the written review when there is one.

    Input: the agent's results and the review ({} when there is none).
    Output: the section's blocks.
    Why: the failures say more than the totals about what to improve next.
    """
    rows = [
        [result["id"], "Key fact not word for word: " + _quoted(result["key_facts_missed"])]
        for result in agent
        if result["key_facts_missed"]
    ]
    rows += [
        [result["id"], "Citations removed: " + ", ".join(result["removed"])]
        for result in agent
        if result["removed"]
    ]
    blocks: list[tuple] = [("heading", "4. What went wrong, and what is next")]
    if review:
        blocks.append(("text", "Found by reading the answers:"))
        blocks.append(("table", ["Id", "What happened"], review["findings"], [8, 92]))
    if rows:
        blocks.append(("text", "Found by code in the agent's answers:"))
        blocks.append(("table", ["Id", "What happened"], sorted(rows), [8, 92]))
    if review:
        blocks.append(("table", ["Next step", "Would fix"], review["next_steps"], [72, 28]))
        blocks.append(("table", ["Limit", "What it means"], review["limits"], [28, 72]))
    else:
        blocks.append(("text", "Nobody has written a review of these runs' answers yet."))
    return blocks


def _quoted(quotes: list[str]) -> str:
    """Write quotes in quotation marks, separated by commas.

    Input: the quotes.
    Output: one line of text, such as "“a”, “b”".
    Why: the reader sees where each quote from the Act starts and ends.
    """
    return ", ".join(f"“{quote}”" for quote in quotes)


def appendix(
    conversations: list[dict], agent: list[dict], alone: list[dict], review: dict
) -> list[tuple]:
    """List every conversation with both outcomes and key facts.

    Input: the conversations, both runs' results and the review.
    Output: the section's blocks.
    Why: the totals can be checked against the single answers behind them.
    """
    labels = review.get("labels", {})
    runs = [
        ({result["id"]: result for result in results}, labels.get(who, {}))
        for who, results in (("agent", agent), ("alone", alone))
    ]
    rows = []
    for conversation in conversations:
        row = [conversation["id"], conversation["title"]]
        for results, names in runs:
            result = results[conversation["id"]]
            word = outcome(result, conversation, names)
            found, missed = len(result["key_facts_found"]), len(result["key_facts_missed"])
            row.append(word if word in RIGHT else f"**{word}**")
            row.append(f"{found} of {found + missed}" if found + missed else "–")
        rows.append(row)
    return [
        ("heading", "Appendix A: every conversation"),
        (
            "text",
            (
                "a = the brief's questions, c = our own, h = hard. Right: it answered as it should."
                " Labels in bold are failures; those about the law come from reading the answer."
            ),
        ),
        (
            "table",
            ["Id", "Question", "Agent", "Key facts", "Model alone", "Key facts"],
            rows,
            [6, 38, 17, 11, 17, 11],
        ),
    ]


def markdown(blocks: list[tuple]) -> str:
    """Write the blocks as Markdown; the bars are left out, since a table has their numbers.

    Input: the blocks from report_blocks().
    Output: the whole report as Markdown text.
    Why: the report can be read on GitHub without opening the PDF.
    """
    parts = []
    for kind, *content in blocks:
        if kind == "title":
            parts.append(f"# {content[0]}")
        elif kind == "heading":
            parts.append(f"## {content[0]}")
        elif kind == "text":
            parts.append(content[0])
        elif kind == "table":
            header, rows, _ = content
            lines = [header, ["---"] * len(header), *rows]
            parts.append("\n".join("| " + " | ".join(line) + " |" for line in lines))
    return "\n\n".join(parts) + "\n"
