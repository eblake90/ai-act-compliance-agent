"""Answer a question from the AI Act's own text, citing each source, or decline."""

from collections.abc import Callable
from functools import cache

from openai import OpenAI

from ai_act_copilot.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL
from ai_act_copilot.rag.citations import check_citations, cited_labels, tag
from ai_act_copilot.rag.lookup import lookup
from ai_act_copilot.rag.pieces import expand_pieces
from ai_act_copilot.rag.search import search

DECLINE = (
    "I can't answer that from the EU AI Act text I have. "
    "This copilot only covers Regulation (EU) 2024/1689. "
    "Try rewording it, or name the article if you know it."
)
# The middle of the widest gap in the tune half's out-of-scope best scores (-7.70 to -4.20);
# the check half splits the same way (-8.10 to -4.65). Known cost: the chatbot question (q06)
# is declined until its retrieval is fixed.
DECLINE_BELOW = -6.0
NOT_ANSWERED = "The sources I found do not answer this."
WORD_BUDGET = 2500  # words of source text sent to the model; a whole unit can be 900 words
# Double quotation marks only: single ones are also apostrophes, and the Act's ‘real-time’.
QUOTES = str.maketrans("", "", '"“”«»„')
SYSTEM = f"""You answer questions about the EU AI Act, Regulation (EU) 2024/1689.
Answer only from the sources in the user's message; use no outside knowledge.
Each source starts with its tag in square brackets. After every claim, cite its source by \
copying its tag exactly, for example [Article 5(1), consolidated]. You may add a point that \
appears in the source's text, for example [Article 5(1), point (f), consolidated].
Never quote the sources and never use quotation marks: say each point in your own words and \
put the tag after it. The reader is shown the cited text itself.
Prefer the consolidated text, unless the question asks about the original text or a change.
If the sources do not answer the question, start your reply with exactly this sentence: \
{NOT_ANSWERED} Then name the closest provisions among the sources, with their tags, and ask \
whether that is what the user meant.
Do not offer further help or actions: you have only these sources.
Keep the answer short and plain."""

LLM = Callable[[list[dict[str, str]]], str]  # chat messages -> the model's reply


def answer(
    question: str,
    version: str | None = None,
    unit_type: str | None = None,
    number: str | None = None,
    llm: LLM | None = None,
) -> dict:
    """Answer a question from the Act's text with citations, or decline.

    Input: the question, the search filters (as in rag.search) and a chat model (the one in
    config if None).
    Output: {"answer", "declined", "sources", "dropped"}: the reply without quotation marks,
    whether the question went unanswered, the sources the reply cites (citation, version,
    matched, score, and the text it cited, from the index) and the citations removed because
    they match no source.
    Why: a lawyer must be able to check every claim against the Act, so a weak search, or a
    reply none of whose citations can be traced to a source, gets the fixed decline; and the
    Act's wording is shown from the index, so the model can never misquote it.
    """
    hits = search(question, top_k=5, version=version, unit_type=unit_type, number=number)
    if not hits or hits[0]["score"] < DECLINE_BELOW:
        return {"answer": DECLINE, "declined": True, "sources": [], "dropped": []}
    sources = within_budget(expand_pieces(hits))
    reply = (llm or default_llm)(prompt(question, sources))
    text, cited, dropped = check_citations(reply, sources)
    text = text.translate(QUOTES)
    not_answered = text.startswith(NOT_ANSWERED)
    if not cited and not not_answered:
        return {"answer": DECLINE, "declined": True, "sources": [], "dropped": dropped}
    return {
        "answer": text,
        "declined": not_answered,
        "sources": [
            {key: source[key] for key in ("citation", "version", "matched", "score")}
            | {"text": cited_text(source, labels)}
            for source, labels in zip(cited, cited_labels(text, cited), strict=True)
        ],
        "dropped": dropped,
    }


def cited_text(source: dict, labels: list[str]) -> str:
    """Fetch from the index the text a reply cited from one source.

    Input: a source and the citations the reply gives it, as written (from cited_labels).
    Output: the stored text of the one citation if there is one, such as the piece of
    "Article 5(1), point (f)"; the whole source for several, or if the lookup finds nothing.
    Why: the cited point is shorter and closer to the claim than the whole unit, and a source
    that is both versions reads the same in each, so the consolidated text stands for both.
    """
    versions = source["version"].split(", ")
    version = "consolidated" if "consolidated" in versions else versions[0]
    found = lookup(labels[0], version) if len(labels) == 1 else None
    return found["text"] if found else source["text"]


def within_budget(sources: list[dict], words: int = WORD_BUDGET) -> list[dict]:
    """Keep the best sources, in order, while their text fits the word budget.

    Input: expanded hits, best first, and the budget in words.
    Output: the leading hits whose texts add up to at most the budget; the first is always
    kept, however long.
    Why: whole units can be long, and a short prompt keeps the model on the best sources.
    """
    kept, total = [], 0
    for source in sources:
        size = len(source["text"].split())
        if kept and total + size > words:
            break
        kept.append(source)
        total += size
    return kept


def prompt(question: str, sources: list[dict]) -> list[dict[str, str]]:
    """Write the chat messages for one question.

    Input: the question and the sources to answer from.
    Output: a system message with the rules and a user message with the question and each
    source as its tag, its heading (if it has one), its amendment status and the Act's text.
    Why: footnotes, links and scores would only distract the model; the heading says what a
    paragraph is about (Article 100 is on fines for Union bodies, which paragraph 2 does not
    repeat), and the version and amendment status let it say which text is in force.
    """
    blocks = [
        "\n".join(
            [tag(source)]
            + ([f"Title: {source['title']}"] if source["title"] else [])
            + [f"Amendment: {source['amendment'] or 'none'}", source["text"]]
        )
        for source in sources
    ]
    user = f"Question: {question}\n\nSources:\n\n" + "\n\n".join(blocks)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


@cache
def _client() -> OpenAI:
    """Create the API client for the chat model once per process.

    Input: none; the address and key come from config (.env).
    Output: an OpenAI-compatible client.
    Why: one client reuses its connection for every question.
    """
    if not LLM_API_KEY:
        raise RuntimeError("LLM_API_KEY is not set: add it to .env (see .env.example).")
    return OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)


def default_llm(messages: list[dict[str, str]]) -> str:
    """Ask the chat model in config for a reply.

    Input: chat messages.
    Output: the model's reply text ("" if it gave none).
    Why: temperature 0 gives the same answer to the same question, which makes answers
    repeatable.
    """
    response = _client().chat.completions.create(model=LLM_MODEL, messages=messages, temperature=0)
    return response.choices[0].message.content or ""
