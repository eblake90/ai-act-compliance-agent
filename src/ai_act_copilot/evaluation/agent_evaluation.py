"""Measure the agent on whole conversations: does it answer or decline, cite and choose well."""

import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from agent_framework import Agent, SupportsChatGetResponse

from ai_act_copilot.agent.copilot_agent import Conversation
from ai_act_copilot.audit_log import log_turn
from ai_act_copilot.rag.answer import DECLINE
from ai_act_copilot.rag.citations import TAG, UNIT_NAME, check_against_act, paste_quotes
from ai_act_copilot.rag.lookup import lookup

SAMPLE_QUESTIONS = Path("evaluation/test_questions/sample_questions.json")  # the brief's ten
QUESTIONS = Path("evaluation/test_questions/agent_questions.json")
HARD_QUESTIONS = Path("evaluation/test_questions/hard_questions.json")  # check only, never tuned on
RESULTS = Path("data/eval/agent_results.json")  # git-ignored: full answers, for reading failures
BARE_RESULTS = Path("data/eval/bare_results.json")
BARE_INSTRUCTIONS = f"""\
You answer questions on the EU Artificial Intelligence Act, Regulation (EU) 2024/1689, from \
your own knowledge. After each statement, cite the provision it rests on in square brackets \
with its version, such as [Article 6(1), consolidated]. If a question is not about the AI \
Act, reply with exactly this sentence: {DECLINE}"""
# a bracket holding several citations, as in "[Article 6(2), consolidated; Annex III, ...]"
SEVERAL = re.compile(r"\[([^\[\]]*;[^\[\]]*)\]")
CURLY_QUOTES = str.maketrans("\u2018\u2019\u201c\u201d", "''\"\"")


def load_conversations(path: Path = QUESTIONS) -> list[dict]:
    """Read the evaluation conversations.

    Input: a JSON file of objects with id, title (a few words, for the report), half ("tune",
    "check" or "hard"), messages (one or more, sent in order), decline (true if the last message must be declined), expected (the
    articles or annexes a good last answer cites), tools (the tools that fit) and key_facts
    (short quotes from the Act a good last answer repeats word for word, each with the
    provision and version it is quoted from).
    Output: the conversations as a list of dicts, in file order.
    Why: the questions live in data, not code, so nothing in the agent can be fitted to them.
    """
    return json.loads(path.read_text(encoding="utf-8"))


def all_conversations() -> list[dict]:
    """Read every conversation: the brief's, then our own, then the hard ones.

    Input: none.
    Output: the conversations of the three files, in that order.
    Why: the run and the report must hold the same questions in the same order.
    """
    paths = (SAMPLE_QUESTIONS, QUESTIONS, HARD_QUESTIONS)
    return [conversation for path in paths for conversation in load_conversations(path)]


async def hold(agent: Agent, conversation: dict) -> list[dict]:
    """Send a conversation's messages to the agent, one after another, in one session.

    Input: the agent from open_agent() and one conversation.
    Output: the turns, as Conversation.ask returns them.
    Why: a follow-up ("what if a human reviews it?") is only meaningful in the session that
    holds the first question, so each conversation gets its own.
    """
    talk = Conversation(agent)
    return [await talk.ask(message) for message in conversation["messages"]]


def bare_agent(chat: SupportsChatGetResponse) -> Agent:
    """Build the baseline: the same chat model with no tools.

    Input: the chat model's client.
    Output: an agent with short instructions to answer from memory and cite in brackets.
    Why: the same questions, model and scoring with and without the tools show what the
    tools add, and a model answering from memory is what a user would get without them.
    """
    return Agent(chat, BARE_INSTRUCTIONS, name="bare-model", default_options={"temperature": 0})


async def hold_bare(agent: Agent, conversation: dict) -> list[dict]:
    """Send a conversation's messages to the bare model, and check its citations in the Act.

    Input: the agent from bare_agent() and one conversation.
    Output: turns shaped like Conversation.ask's: time, session, model, question, the answer,
    "sources" (citations the index holds), "removed_citations" (citations the Act does not
    hold, as written), no tool calls, tokens and seconds. Each turn is written to the audit
    log, as the agent's are.
    Why: the baseline is scored by the same rules as the agent; its citations are only
    looked up, not removed, to count how often a model from memory cites a provision that
    does not exist. Its instructions do not ask for one citation per bracket, so a bracket
    listing several is read as one bracket each.
    """
    session, turns = agent.create_session(), []
    for message in conversation["messages"]:
        start = perf_counter()
        time = datetime.now(UTC).isoformat(timespec="seconds")
        reply = await agent.run(message, session=session)
        text = reply.text.strip()
        each = _one_per_bracket(text)
        _, sources, missing = check_against_act(each, set(UNIT_NAME.findall(each)))
        turns.append(
            {
                "time": time,
                "session": session.session_id,
                "model": getattr(agent.client, "model", None),
                "question": message,
                "answer": text,
                "sources": sources,
                "removed_citations": missing,
                "tool_calls": [],
                "tokens": dict(reply.usage_details or {}),
                "seconds": round(perf_counter() - start, 3),
            }
        )
        log_turn(turns[-1])
    return turns


def _one_per_bracket(text: str) -> str:
    """Split every bracket that lists several citations into one bracket per citation.

    Input: an answer, such as "High-risk [Article 6(2), consolidated; Annex III, consolidated]."
    Output: the same answer with "[Article 6(2), consolidated] [Annex III, consolidated]".
    Why: the bare model is told only to cite in brackets, and a list in one bracket names
    real provisions; only a citation the Act lacks should count against it.
    """
    return SEVERAL.sub(
        lambda match: " ".join(f"[{part.strip()}]" for part in match[1].split(";")), text
    )


def score(conversation: dict, turns: list[dict]) -> dict:
    """Check the last answer of one conversation by rule.

    Input: the conversation and its turns.
    Output: id, half, declined, right_outcome (an empty answer is never right),
    cites_expected (None when nothing is expected), fitting_tool (None when no tool is
    expected), the key facts found and missed, the tools called in order, the removed
    citations, and the tokens and seconds of all turns.
    Why: each check is a fact read from the turns, so a failure points to its cause in the
    trace. A rule cannot judge whether an answer states the law correctly, but it can tell
    whether the answer repeats the Act's own words for the facts that matter, such as a date.
    """
    last = turns[-1]
    declined = DECLINE in last["answer"]
    answered = bool(last["answer"].strip()) and not declined
    cited = {UNIT_NAME.match(source["citation"])[0] for source in last["sources"]}
    tools = [call["tool"] for turn in turns for call in turn["tool_calls"]]
    expected, fitting = set(conversation["expected"]), set(conversation["tools"])
    shown = paste_quotes(last["answer"], last["sources"])  # a quote's words are the user's too
    said = _plain(TAG.sub("", shown)).casefold()  # the answer's words, not its tags
    quotes = [fact["quote"] for fact in conversation["key_facts"]]
    return {
        "id": conversation["id"],
        "half": conversation["half"],
        "declined": declined,
        "right_outcome": declined if conversation["decline"] else answered,
        "cites_expected": bool(cited & expected) if expected else None,
        "fitting_tool": bool(fitting.intersection(tools)) if fitting else None,
        "key_facts_found": [quote for quote in quotes if _plain(quote).casefold() in said],
        "key_facts_missed": [quote for quote in quotes if _plain(quote).casefold() not in said],
        "tools": tools,
        "removed": [removed for turn in turns for removed in turn["removed_citations"]],
        "tokens": sum(turn["tokens"].get("total_token_count") or 0 for turn in turns),
        "seconds": round(sum(turn["seconds"] for turn in turns), 1),
    }


def _plain(text: str) -> str:
    """Write text without its spaces and with straight quotes.

    Input: any text, such as "EUR 35 000 000" or an answer.
    Output: the same characters without spaces, line breaks or curly quotes ("EUR35000000").
    Why: a key fact must be quoted word for word, but the Act's text has non-breaking spaces
    and line breaks where an answer has plain spaces, and either may use curly quotes.
    """
    return re.sub(r"\s+", "", text.translate(CURLY_QUOTES))


def wrong_key_facts(
    conversations: list[dict], find: Callable[[str, str], dict | None] = lookup
) -> list[str]:
    """List every key fact that is not word for word in the provision it is quoted from.

    Input: the conversations and the function that reads a provision's text (lookup on the
    index by default).
    Output: one line for each key fact whose provision is missing in that version, or whose
    text does not hold the quote; an empty list when every quote is real.
    Why: a key fact scores answers, so a misquoted one would mark a right answer wrong; it is
    checked against the stored Act before every run, never against past answers.
    """
    wrong = []
    for conversation in conversations:
        for fact in conversation["key_facts"]:
            unit = find(fact["in"], fact["version"])
            if not unit or _plain(fact["quote"]) not in _plain(unit["text"]):
                wrong.append(
                    f'{conversation["id"]}: "{fact["quote"]}" is not in '
                    f"{fact['in']}, {fact['version']}"
                )
    return wrong


async def run(
    agent: Agent,
    conversations: list[dict],
    show: Callable[[dict], None] = lambda result: None,
    talk: Callable[[Agent, dict], Awaitable[list[dict]]] = hold,
) -> tuple[list[dict], list[list[dict]]]:
    """Hold every conversation with the agent and score it.

    Input: the agent, the conversations, a function to call with each score as it is ready
    (optional) and how to hold a conversation (hold for the agent, hold_bare for the
    baseline).
    Output: the scores and, in the same order, each conversation's turns.
    Why: one agent (one MCP server) serves all conversations, each in its own session, so the
    run measures the agent the user talks to, at the cost of one server start.
    """
    results, all_turns = [], []
    for conversation in conversations:
        turns = await talk(agent, conversation)
        results.append(score(conversation, turns))
        all_turns.append(turns)
        show(results[-1])
    return results, all_turns


def summarise(results: list[dict]) -> dict[str, dict[str, int]]:
    """Count the checks per half of the question set.

    Input: the scores of every conversation.
    Output: for each half: conversations, right outcomes, citing an expected source (out of
    those that expect one), a fitting tool (out of those that expect one), key facts found
    (out of all key facts), removed citations, tool calls, tokens and seconds.
    Why: the tune half shows what was fixed on; the check half, never tuned on, shows how
    well that holds on new questions.
    """
    summary: dict[str, dict[str, int]] = {}
    for result in results:
        half = summary.setdefault(
            result["half"],
            dict.fromkeys(
                (
                    "conversations",
                    "right outcome",
                    "cites expected",
                    "of expected",
                    "fitting tool",
                    "of tools",
                    "key facts",
                    "of key facts",
                    "removed citations",
                    "tool calls",
                    "tokens",
                    "seconds",
                ),
                0,
            ),
        )
        half["conversations"] += 1
        half["right outcome"] += result["right_outcome"]
        if result["cites_expected"] is not None:
            half["of expected"] += 1
            half["cites expected"] += result["cites_expected"]
        if result["fitting_tool"] is not None:
            half["of tools"] += 1
            half["fitting tool"] += result["fitting_tool"]
        half["key facts"] += len(result["key_facts_found"])
        half["of key facts"] += len(result["key_facts_found"]) + len(result["key_facts_missed"])
        half["removed citations"] += len(result["removed"])
        half["tool calls"] += len(result["tools"])
        half["tokens"] += result["tokens"]
        half["seconds"] += result["seconds"]
    return summary


def save(results: list[dict], turns: list[list[dict]], path: Path = RESULTS) -> None:
    """Write every score with its full turns to a JSON file.

    Input: the scores and, in the same order, each conversation's turns.
    Output: none; the file and its folder are made when missing.
    Why: a failed check is read in the full answer and tool calls, not in the counts.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [result | {"turns": turn} for result, turn in zip(results, turns, strict=True)]
    path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
