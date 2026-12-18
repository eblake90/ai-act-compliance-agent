"""Tag sources for the chat model and check the citations in its reply against them."""

import re

from ai_act_copilot.config import VERSIONS

TAG = re.compile(r"\s?\[([^\[\]]+)\]")
VERSION_TAIL = re.compile(rf"(?:, (?:{'|'.join(VERSIONS)}))+$")
# one point, such as "point (f)" or "point (a)(i)", or several, such as "points (a)–(d)"
POINTS = re.compile(r", points? ((?:\(\w+\))+(?:(?: ?[–-] ?|, and |, | and | to )(?:\(\w+\))+)*)")
LABEL = re.compile(r"\(\w+\)")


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
    has; it may add point labels, such as "point (f)" or "points (a)–(d)", only if every
    label it names is in the source's text.
    """
    tail = VERSION_TAIL.search(cited)
    if not tail:
        return None
    place = cited[: tail.start()]
    versions = set(tail[0].removeprefix(", ").split(", "))
    for position, source in enumerate(sources):
        if not versions <= set(source["version"].split(", ")):
            continue
        if place == source["citation"]:
            return position
        points = POINTS.fullmatch(place.removeprefix(source["citation"]))
        labels = LABEL.findall(points[1]) if points and place.startswith(source["citation"]) else []
        if labels and all(label in source["text"] for label in labels):
            return position
    return None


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
