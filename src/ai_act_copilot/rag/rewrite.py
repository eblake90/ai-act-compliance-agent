"""Rewrite a question into the words and forms the Act uses."""

import re
from collections import defaultdict

from ai_act_copilot.ingestion.index import FOOTNOTES

ANNEX_IN_DIGITS = re.compile(r"\b(annex(?:es)?) (\d{1,2})\b", re.IGNORECASE)
PARAGRAPH_AFTER = re.compile(r"\b(article \d+[a-z]?),? paragraph (\d+[a-z]?)\b", re.IGNORECASE)
PARAGRAPH_BEFORE = re.compile(r"\bparagraph (\d+[a-z]?) of (article \d+[a-z]?)\b", re.IGNORECASE)
# The Act numbers its annexes in Roman numerals; people often write "Annex 3" for Annex III.
ROMANS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
ROMANS += tuple("X" + numeral for numeral in ROMANS)  # XI to XX
# A footnote that names another act starts with it ("Regulation (EU) 2016/679 of ...") and
# may give its short title in brackets just before the Official Journal reference.
FOOTNOTE_ACT = re.compile(
    r"(?:Regulation|Directive|Decision)(?: \([A-Za-z, ]+\))?(?: No)? (\d+/\d+)\S*"
)
SHORT_TITLE = re.compile(r"\(([A-Z][^()]*)\) \(OJ")
OWN_ACT = "2024/1689"  # the AI Act itself, which needs no nickname


def roman(number: str) -> str:
    """Write an annex number given in digits as the Roman numeral the Act uses.

    Input: an annex number, such as "3" or "III".
    Output: "III" for "3"; a number already in Roman numerals, or above 20, is returned as is.
    Why: the Act numbers annexes I to XIV, but a question may say "Annex 3".
    """
    if number.isdigit() and 0 < int(number) <= len(ROMANS):
        return ROMANS[int(number) - 1]
    return number


def annexes_in_roman(question: str) -> str:
    """Rewrite annex numbers a question gives in digits as the Act's Roman numerals.

    Input: the question, such as "Which systems are listed in Annex 3?".
    Output: the same question with "Annex III"; anything else is left as it was.
    Why: the meaning search and the re-ranker read the question as written, and "3" pulls
    them toward every "point 3" and "(3)"; written "Annex III", it matches the Act's text.
    """
    return ANNEX_IN_DIGITS.sub(lambda match: f"{match[1]} {roman(match[2])}", question)


def paragraphs_in_brackets(question: str) -> str:
    """Rewrite "Article 6 paragraph 1" and "paragraph 1 of Article 6" as "Article 6(1)".

    Input: the question.
    Output: the same question with each such paragraph reference in the Act's own form.
    Why: the Act cites paragraphs as "Article 6(1)", so that is the form both searches and
    the re-ranker can match; only questions are rewritten, never the Act's text.
    """
    question = PARAGRAPH_AFTER.sub(r"\1(\2)", question)
    return PARAGRAPH_BEFORE.sub(r"\2(\1)", question)


def nicknames(texts: list[str]) -> dict[str, str]:
    """Find the short names of other acts the AI Act cites, from its own footnotes.

    Input: stored chunk texts; footnotes follow "\nFootnotes: ", separated by " | ".
    Output: nickname -> the act it stands for, such as "GDPR" -> "Regulation (EU) 2016/679,
    General Data Protection Regulation". Both the short title and its initials (3 or more
    capitals) are nicknames; a nickname that would point to two acts is left out.
    Why: people say "GDPR", the Act says "Regulation (EU) 2016/679"; reading the names from
    the footnotes means no hand-kept list to go stale.
    """
    acts = defaultdict(set)
    for text in texts:
        for note in text.partition(FOOTNOTES)[2].split(" | "):
            act, title = FOOTNOTE_ACT.match(note), SHORT_TITLE.search(note)
            if act and title and act[1] != OWN_ACT:
                label = f"{act[0]}, {title[1]}"
                initials = "".join(word[0] for word in title[1].split() if word[0].isupper())
                acts[title[1]].add(label)
                if len(initials) >= 3:
                    acts[initials].add(label)
    return {name: labels.pop() for name, labels in acts.items() if len(labels) == 1}


def expand_question(question: str, names: dict[str, str]) -> str:
    """Add the full name of any act the question calls by a nickname.

    Input: the question and the table from nicknames().
    Output: the question, followed by "(Regulation (EU) 2016/679, General Data Protection
    Regulation)" style text for each act it names; unchanged if it names none.
    Why: both searches then see the words the Act itself uses. Initials must match in
    capitals ("DSA"), titles in any case, and only as whole words.
    """
    labels = []
    for name, label in names.items():
        flags = 0 if name.isupper() else re.IGNORECASE
        if label not in labels and re.search(rf"\b{re.escape(name)}\b", question, flags):
            labels.append(label)
    return question + "".join(f" ({label})" for label in labels)
