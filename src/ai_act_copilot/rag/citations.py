"""Tag sources for the chat model and check the citations in its reply against them."""

import re
from collections.abc import Callable

from ai_act_copilot.config import VERSIONS
from ai_act_copilot.rag.lookup import lookup

TAG = re.compile(r"\s?\[([^\[\]]+)\]")
VERSION_TAIL = re.compile(rf"(?:, (?:{'|'.join(VERSIONS)}))+$")
# one point, such as "point (f)" or "point (a)(i)", or several, such as "points (a)–(d)"
POINTS = re.compile(r", points? ((?:\(\w+\))+(?:(?: ?[–-] ?|, and |, | and | to )(?:\(\w+\))+)*)")
# labels written straight after the citation, as in "Article 5(1)(f)" or "point 3(b)"
GLUED = re.compile(r"(?:\(\w+\))+")
LABEL = re.compile(r"\(\w+\)")
# the article, annex or recital a citation sits in, such as "Article 6" in "Article 6(2)"
UNIT_NAME = re.compile(r"Article \d+[a-z]?|Annex [IVX]+|Recital \d+")
# a point written like a paragraph, as in "Article 16(a)", which the index holds as
# "Article 16, point (a)" because Article 16 has points and no paragraphs
POINT_AS_PARAGRAPH = re.compile(r"^(Article \d+[a-z]?)(\(\w+\))")
# "point" with no comma before it, as in "Annex III point 4(a)" for "Annex III, point 4(a)"
MISSING_COMMA = re.compile(r"(?<!,) (points? )")
# labels glued after a written-out point, as in "Article 113, point (c)(i)": the index
# keeps such sub-points inside the text of their point
SUB_POINT = re.compile(r"(, point \(\w+\))(?:\(\w+\))+$")
# a provision the agent shows word for word, as in "{{Article 113, consolidated}}": code
# pastes the Act's text there, so the model never retypes it
QUOTE = re.compile(r"\{\{([^{}]+)\}\}")
# words in double quotation marks; straight ones do not say which end they are, so they are
# read within one line
QUOTED = re.compile(r'“([^“”]+)”|"([^"\n]+)"')
ELLIPSIS = re.compile(r"\[?(?:…|\.\.\.)\]?")
# quotation marks written straight, and no asterisks, which set words in bold
PLAIN_MARKS = str.maketrans("“”‘’", "\"\"''", "*")
SHORTEST_QUOTE = 3  # words; shorter ones are mostly names, such as "high-risk"


def tag(source: dict) -> str:
    """Write the tag the chat model must copy to cite a source.

    Input: a source (a whole unit from expand_pieces).
    Output: its citation and version in square brackets, such as
    "[Article 5(1), consolidated]" or "[Article 3, point (39), original, consolidated]".
    Why: one exact form is easy for the model to copy and easy to check.
    """
    return f"[{source['citation']}, {source['version']}]"


def cited_source(cited: str, sources: list[dict]) -> int | None:
    """Find the source one citation points to.

    Input: the words inside one pair of square brackets, such as
    "Article 5(1), point (f), consolidated", and the sources the model was given.
    Output: the position of the matching source, or None if there is none.
    Why: a citation is real only if it names a source's citation in versions that source
    has; it may add point labels, written out ("point (f)", "points (a)–(d)") or glued on
    ("Article 5(1)(f)", "point 3(b)"), only if every label it names is in the source's text.
    A missing comma before "point" is put back first.
    """
    tail = VERSION_TAIL.search(cited)
    if not tail:
        return None
    place = MISSING_COMMA.sub(r", \1", cited[: tail.start()])
    versions = set(tail[0].removeprefix(", ").split(", "))
    for position, source in enumerate(sources):
        if not versions <= set(source["version"].split(", ")):
            continue
        if place == source["citation"]:
            return position
        rest = place.removeprefix(source["citation"])
        points = POINTS.fullmatch(rest) or GLUED.fullmatch(rest)
        labels = LABEL.findall(points[0]) if points and rest != place else []
        if labels and all(label in source["text"] for label in labels):
            return position
    return None


def cited_labels(text: str, sources: list[dict]) -> list[list[str]]:
    """List, for each source, the citations a checked reply gives it, without the versions.

    Input: a reply already passed through check_citations and the sources it cites.
    Output: one list per source, in the same order, of its citations as written, such as
    ["Article 5(1), point (f)"]; each citation once, in the order they appear.
    Why: the text shown under a source should be the part the reply cited, which may be one
    point of it rather than the whole unit.
    """
    labels: list[list[str]] = [[] for _ in sources]
    for match in TAG.finditer(text):
        cited = match[1].strip()
        position = cited_source(cited, sources)
        label = VERSION_TAIL.sub("", cited)
        if position is not None and label not in labels[position]:
            labels[position].append(label)
    return labels


def check_citations(reply: str, sources: list[dict]) -> tuple[str, list[dict], list[str]]:
    """Remove every citation from a reply that does not point to one of its sources.

    Input: the chat model's reply and the sources it was given.
    Output: the reply without the bad citations, the sources it does cite (in the order
    given) and the citations that were removed, as written.
    Why: a made-up citation in a legal answer is worse than none, and this check does not
    depend on the model keeping its instructions.
    """
    cited: set[int] = set()
    dropped: list[str] = []

    def keep_if_real(match: re.Match) -> str:
        """Keep a bracketed citation that names a source; cut it and note it otherwise."""
        position = cited_source(match[1].strip(), sources)
        if position is None:
            dropped.append(match[1].strip())
            return ""
        cited.add(position)
        return match[0]

    text = TAG.sub(keep_if_real, reply).strip()
    return text, [sources[position] for position in sorted(cited)], dropped


def named_units(result: object) -> set[str]:
    """Name the articles, annexes and recitals that a tool result shows.

    Input: a tool result, parsed from JSON.
    Output: the name behind every "citation" in it, at any depth, such as {"Article 6",
    "Annex III", "Recital 31"}.
    Why: the agent may cite only what its tools showed it; a tool shows whole articles and
    annexes as well as single paragraphs, so the check works on the name they sit in.
    """
    if isinstance(result, list):
        return set().union(*(named_units(item) for item in result))
    if not isinstance(result, dict):
        return set()
    names = set().union(*(named_units(value) for value in result.values()))
    name = UNIT_NAME.match(str(result.get("citation", "")))
    return names | {name[0]} if name else names


def texts_in(result: object) -> list[str]:
    """List every piece of text in a tool result.

    Input: a tool result, parsed from JSON.
    Output: its texts, at any depth, in order.
    Why: a quotation is checked against everything the tools returned, such as the Act's
    text, an article's title or the title of a research paper.
    """
    if isinstance(result, str):
        return [result]
    if isinstance(result, dict):
        result = list(result.values())
    return [text for item in result for text in texts_in(item)] if isinstance(result, list) else []


def check_quotes(reply: str, texts: list[str]) -> tuple[str, list[str]]:
    """Take the quotation marks off words that are not an exact quote.

    Input: the agent's reply, before paste_quotes, and the texts it may quote: what the
    tools returned and what the user wrote.
    Output: the reply, and the words that lost their quotation marks.
    Why: quotation marks in a legal answer promise the exact words, but the model types them
    itself and may change some. The words stay, as the model's own; no sentence is lost.
    Only spaces, capitals, bold type, the style of quotation marks and end punctuation may
    differ, and each part around an ellipsis must be there.
    """
    known = [_plain_words(text) for text in texts]
    unquoted: list[str] = []

    def keep_if_exact(match: re.Match) -> str:
        """Keep the quotation marks if every part of the quote is in one of the texts."""
        words = match[1] or match[2]
        if len(words.split()) < SHORTEST_QUOTE or QUOTE.search(words):
            return match[0]
        parts = [_plain_words(part).strip(" .,;:") for part in ELLIPSIS.split(words)]
        whole = [re.compile(rf"(?<!\w){re.escape(part)}(?!\w)") for part in parts if part]
        if all(any(part.search(text) for text in known) for part in whole):
            return match[0]
        unquoted.append(words)
        return words

    return QUOTED.sub(keep_if_exact, reply), unquoted


def _plain_words(text: str) -> str:
    """Write text in small letters, with single spaces, straight quotation marks and no bold.

    Input: any text.
    Output: the same words in that form.
    Why: the Act's text has non-breaking spaces, line breaks and curly quotation marks where
    a reply has plain ones, and a reply may set words in bold; that makes no quote inexact.
    """
    return " ".join(text.translate(PLAIN_MARKS).casefold().split())


def check_against_act(
    reply: str, shown: set[str], find: Callable[[str, str], dict | None] | None = None
) -> tuple[str, list[dict], list[str]]:
    """Remove every citation from a reply that the tools did not show or the Act does not hold.

    Input: the agent's reply, the names of the articles, annexes and recitals its tools
    showed in this conversation (from named_units), and the function that reads a citation's
    text (lookup on the index if None).
    Output: the reply without the bad citations, the Act's text for each citation it keeps
    (in order, each once) and the citations removed, as written. A quote such as
    "{{Article 113, consolidated}}" is checked the same way, must name one version, and is
    rewritten with the Act's own citation, so paste_quotes finds its text.
    Why: a tool may show a whole article while the agent cites one paragraph of it, so the
    check asks the Act itself whether that paragraph exists in the version named; a made-up
    or misnumbered citation never reaches a lawyer.
    """
    find = find or lookup
    cited: list[dict] = []
    dropped: list[str] = []

    def keep_if_real(match: re.Match) -> str:
        """Keep a bracketed citation the Act holds; cut it and note it otherwise."""
        unit = _act_text(match[1].strip(), shown, find)
        if unit is None:
            dropped.append(match[1].strip())
            return ""
        if unit not in cited:
            cited.append(unit)
        return match[0]

    def keep_if_one_version(match: re.Match) -> str:
        """Keep a quote of one provision in one version, written as the Act's own citation."""
        unit = _act_text(match[1].strip(), shown, find)
        if unit is None or ", " in unit["version"]:
            dropped.append(match[1].strip())
            return ""
        if unit not in cited:
            cited.append(unit)
        return "{{" + tag(unit).strip("[]") + "}}"

    text = QUOTE.sub(keep_if_one_version, TAG.sub(keep_if_real, reply)).strip()
    return text, cited, dropped


def paste_quotes(answer: str, sources: list[dict], frame: str = "{text}") -> str:
    """Put the Act's exact text where an answer asks to show a provision.

    Input: an answer checked by check_against_act, its sources and how to set out each
    quote, with {citation} and {text} in it (the bare text by default).
    Output: the answer with each "{{Article 113, consolidated}}" replaced by that frame.
    Why: the Act's words are pasted from the index, never retyped by the model, so a quote
    is exact and costs no output tokens.
    """

    def paste(match: re.Match) -> str:
        """Set out the source the quote names."""
        for source in sources:
            if match[1] == f"{source['citation']}, {source['version']}":
                return frame.format(citation=match[1], text=source["text"])
        return match[0]

    return QUOTE.sub(paste, answer)


def _act_text(cited: str, shown: set[str], find: Callable[[str, str], dict | None]) -> dict | None:
    """Read the Act's text for one citation, if the tools showed what it sits in.

    Input: the words inside one pair of square brackets, such as "Article 6(2), consolidated",
    the names the tools showed and the lookup function.
    Output: the unit as lookup returns it, with the versions cited, or None if the tools did
    not show its article, annex or recital, or any cited version lacks it.
    Why: lookup falls back to the enclosing unit for a point it does not store, so the point
    labels are then checked against that unit's text, as for Part B answers. An article made
    of points, such as Article 16, is often cited as "Article 16(a)"; when no paragraph has
    that label, the citation is read as "Article 16, point (a)", but only a stored point
    counts then, never the whole article lookup falls back to. Points are also compared
    written short, so "Article 5(1)(c)" matches the stored "Article 5(1), point (c)", and a
    sub-point below a stored point, such as "Article 5(1)(h)(i)" or "Article 113, point
    (c)(i)", is kept when its label is in that point's text in every version cited. A
    missing comma before "point" is put back first: it changes how the citation is written,
    not which provision it names.
    """
    tail = VERSION_TAIL.search(cited)
    name = UNIT_NAME.match(cited)
    if not tail or not name or name[0] not in shown:
        return None
    place = MISSING_COMMA.sub(r", \1", cited[: tail.start()])
    versions = tail[0].removeprefix(", ").split(", ")
    as_point = POINT_AS_PARAGRAPH.sub(r"\1, point \2", place)
    for reading in dict.fromkeys([place, as_point, SUB_POINT.sub(r"\1", as_point)]):
        units = [find(reading, version) for version in versions]
        if reading != place and not all(", point " in unit["citation"] for unit in units if unit):
            continue
        if all(units):
            full = (place if reading == place else as_point) + tail[0]
            units = [unit | {"version": ", ".join(versions)} for unit in units]
            return units[-1] if all(_holds(full, unit) for unit in units) else None
    return None


def _holds(cited: str, unit: dict) -> bool:
    """Tell whether one unit's text holds everything a citation names.

    Input: a citation with its versions, such as "Article 113, point (c)(i), consolidated",
    and the unit lookup found for it in one of those versions.
    Output: True if the citation names the unit, or a point whose labels are in its text.
    Why: points are written out or glued on ("5(1), point (h)" is "5(1)(h)"), so both forms
    are compared.
    """
    short = unit | {"citation": _short(unit["citation"])}
    return (
        cited_source(cited, [unit]) is not None or cited_source(_short(cited), [short]) is not None
    )


def _short(citation: str) -> str:
    """Write a citation's points glued on, as in "Article 5(1)(c)".

    Input: a citation, such as "Article 5(1), point (c)".
    Output: the same citation without ", point ", such as "Article 5(1)(c)".
    Why: the index and the model may write the same point in these two ways.
    """
    return citation.replace(", point ", "")
