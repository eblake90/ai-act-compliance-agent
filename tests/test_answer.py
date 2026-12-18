import pytest

from ai_act_copilot.rag import answer as answering
from ai_act_copilot.rag.answer import (
    DECLINE,
    DECLINE_BELOW,
    NOT_ANSWERED,
    answer,
    cited_text,
    within_budget,
)


def source(citation: str, version: str, score: float, text: str, **fields) -> dict:
    """Return an expanded search hit with every field a source can carry."""
    hit = {"citation": citation, "version": version, "score": score, "text": text}
    hit |= {"matched": [citation], "amendment": "", "title": "", "footnotes": "OJ L 1"}
    hit |= {"source_url": "u"}
    return hit | fields


BAN = source(
    "Article 5(1)",
    "consolidated",
    3.0,
    "1. The following AI practices shall be prohibited: (f) emotion recognition at work.",
    matched=["Article 5(1), point (f)"],
    amendment="amended",
    title="Prohibited AI practices",
)
RECITAL = source("Recital 44", "original", 1.0, "Emotion recognition is unreliable.")
POINT_F = "1. The following AI practices shall be prohibited: (f) emotion recognition at work."
STORED = {("Article 5(1), point (f)", "consolidated"): POINT_F}  # what the fake index holds


@pytest.fixture
def found(monkeypatch):
    """Make search return BAN and RECITAL, as already expanded, and lookup read STORED."""
    monkeypatch.setattr(answering, "search", lambda question, **filters: [BAN, RECITAL])
    monkeypatch.setattr(answering, "expand_pieces", lambda hits: hits)
    monkeypatch.setattr(answering, "lookup", fake_lookup)


def fake_lookup(label: str, version: str) -> dict | None:
    """Find a label in STORED, as lookup would in the index."""
    text = STORED.get((label, version))
    return {"citation": label, "version": version, "text": text} if text else None


def test_low_best_score_declines_without_calling_the_model(monkeypatch):
    """A best hit below DECLINE_BELOW gets the fixed decline, and the model is never asked."""
    weak = source("Recital 1", "original", DECLINE_BELOW - 1, "Text.")
    monkeypatch.setattr(answering, "search", lambda question, **filters: [weak])

    def llm(messages):
        raise AssertionError("the model must not be called")

    result = answer("What is the corporate tax rate in Malta?", llm=llm)

    assert result == {"answer": DECLINE, "declined": True, "sources": [], "dropped": []}


def test_prompt_holds_only_tag_title_amendment_and_text(found):
    """Each source reaches the model as its tag, heading, amendment and text; no empty heading."""
    seen = []

    def llm(messages):
        seen.extend(messages)
        return "It is banned [Article 5(1), point (f), consolidated]."

    answer("Can my company read employees' emotions?", llm=llm)

    user = seen[1]["content"]
    assert (
        "[Article 5(1), consolidated]\nTitle: Prohibited AI practices\nAmendment: amended\n"
        "1. The following" in user
    )
    assert "[Recital 44, original]\nAmendment: none\nEmotion" in user
    assert "OJ L 1" not in user and "3.0" not in user and "point (f)" not in user


def test_answer_keeps_valid_citations_and_lists_the_dropped(found):
    """Invented citations are cut; the result lists the sources cited and what was dropped."""
    reply = "It is banned [Article 5(1), point (f), consolidated]. Fines [Article 99, original]."

    result = answer("Is it allowed?", llm=lambda messages: reply)

    assert result["answer"] == "It is banned [Article 5(1), point (f), consolidated]. Fines."
    assert result["declined"] is False
    assert result["dropped"] == ["Article 99, original"]
    assert result["sources"] == [
        {"citation": "Article 5(1)", "version": "consolidated", "matched": BAN["matched"]}
        | {"score": 3.0, "text": POINT_F}
    ]


def test_answer_with_only_invented_citations_is_declined(found):
    """An answer left with no valid citation cannot be checked, so it gets the fixed decline."""
    result = answer("Is it allowed?", llm=lambda messages: "Yes [Article 999, consolidated].")

    assert result == {
        "answer": DECLINE,
        "declined": True,
        "sources": [],
        "dropped": ["Article 999, consolidated"],
    }


def test_model_saying_the_sources_do_not_answer_is_a_decline_that_points_on(found):
    """The model's own not-answered reply is kept, with its closest sources, as a decline."""
    reply = f"{NOT_ANSWERED} The closest is [Recital 44, original]. Is that what you meant?"

    result = answer("What is the GDPR fine?", llm=lambda messages: reply)

    assert (result["answer"], result["declined"]) == (reply, True)
    assert [s["citation"] for s in result["sources"]] == ["Recital 44"]


def test_budget_keeps_the_first_source_however_long():
    """The first source is kept even past the budget; later ones only while they fit."""
    long = source("Article 5(1)", "consolidated", 3.0, "word " * 30)
    short = source("Recital 44", "original", 1.0, "word " * 5)

    assert within_budget([long, short], words=10) == [long]
    assert within_budget([short, long], words=10) == [short]
    assert within_budget([short, short], words=10) == [short, short]


def test_quotation_marks_are_removed_and_apostrophes_kept(found):
    """Double quotation marks of any style are cut from the reply; apostrophes stay."""
    reply = 'It is “banned” and "out", says the employer’s «rule» [Recital 44, original].'

    result = answer("Is it allowed?", llm=lambda messages: reply)

    assert (
        result["answer"] == "It is banned and out, says the employer’s rule [Recital 44, original]."
    )


def test_the_model_is_told_not_to_quote(found):
    """The rules tell the model to paraphrase and never use quotation marks."""
    seen = []
    answer(
        "Is it allowed?", llm=lambda messages: seen.extend(messages) or "No [Recital 44, original]."
    )

    assert "never use quotation marks" in seen[0]["content"]


def test_cited_text_is_the_one_cited_point_else_the_whole_source(monkeypatch):
    """One cited label shows its stored text; several, or one not stored, show the source."""
    monkeypatch.setattr(answering, "lookup", fake_lookup)
    merged = BAN | {"version": "original, consolidated"}

    assert cited_text(merged, ["Article 5(1), point (f)"]) == POINT_F
    assert cited_text(BAN, ["Article 5(1), point (f)", "Article 5(1)(a)"]) == BAN["text"]
    assert cited_text(BAN, ["Article 5(1), point (z)"]) == BAN["text"]
