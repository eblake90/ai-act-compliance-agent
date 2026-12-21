"""The obligations tool: what the Act requires of one role for one risk category."""

import re
from typing import Annotated, Literal, TypedDict, get_args

from chromadb.api.models.Collection import Collection
from pydantic import Field

from ai_act_copilot.rag.lookup import lookup
from ai_act_copilot.rag.pieces import default_collection

Role = Literal["provider", "deployer", "importer", "distributor"]
RiskCategory = Literal["prohibited", "high-risk", "transparency obligations", "minimal risk"]
VERSION = "consolidated"  # the text in force
# Each category's chapter, found by the start of its title, so a renumbering cannot break it.
CHAPTERS = {
    "prohibited": "Prohibited AI practices",
    "high-risk": "High-risk AI systems",
    "transparency obligations": "Transparency obligations",
}
# The high-risk chapter's section on who must do what; its other sections set requirements
# for the system itself, which reach a role through these articles.
DUTIES_SECTION = "Obligations of providers and deployers"
OTHER_DUTIES = (
    "Duties set elsewhere in the Act, such as AI literacy, conformity assessment, "
    "registration or post-market monitoring, are not listed: find them with search_ai_act."
)


class Obligation(TypedDict):
    citation: str
    title: str
    located_in: str
    text: str
    source_url: str


class Obligations(TypedDict):
    role: Role
    risk_category: RiskCategory
    obligations: list[Obligation]
    note: str


def list_obligations(
    role: Annotated[Role, Field(description="The organisation's role for the AI system.")],
    risk_category: Annotated[
        RiskCategory, Field(description="The risk category, as classify_use_case returns it.")
    ],
) -> Obligations:
    """List what the EU AI Act requires of one role for one risk category, with citations.

    Input: the role (provider, deployer, importer or distributor) and the risk category.
    Output: the provisions of the consolidated text that set the role's duties, each with
    its citation, title and link, and a note on what the list leaves out. Prohibited
    practices apply to every role; minimal risk has no listed duties.
    Why: use it after classify_use_case to answer "what do we have to do?"; the list comes
    from the Act's own chapters and wording, so it is the same on every call.
    """
    collection = default_collection()
    chapter = CHAPTERS.get(risk_category, "")
    if risk_category == "prohibited":
        found = [_obligation(_article(n, collection)) for n in _articles(collection, chapter)]
    elif risk_category == "high-risk":
        articles = [_article(n, collection) for n in _articles(collection, chapter, DUTIES_SECTION)]
        found = [
            _obligation(article)
            for article in articles
            if any(role in _roles(line) for line in article["text"].splitlines())
        ]
    elif risk_category == "transparency obligations":
        paragraphs = [p for n in _articles(collection, chapter) for p in _paragraphs(n, collection)]
        mine = [p["citation"] for p in paragraphs if role in _roles(p["text"])]
        found = [p for p in paragraphs if p["citation"] in mine or _refers_to(p, mine)]
    else:
        found = []
    kind = risk_category.removesuffix(" obligations")
    none = f"The Act sets no {kind} duties for {role}s. " if not found else ""
    return {
        "role": role,
        "risk_category": risk_category,
        "obligations": found,
        "note": none + OTHER_DUTIES,
    }


def _subject(text: str) -> str:
    """Return the words before "shall" in the first sentence of a provision that has one.

    Input: the text of one paragraph or line.
    Output: the words that say who must act, such as "1. Deployers of high-risk AI
    systems", or "" when the text sets no duty.
    Why: the Act names who carries a duty just before "shall"; a role named later in the
    sentence is someone the duty is owed to, such as "inform the provider".
    """
    sentences = re.split(r"(?<=\.) (?=[A-Z])", text)
    return next((s.split(" shall")[0] for s in sentences if " shall" in s), "")


def _roles(text: str) -> set[str]:
    """Name the roles that carry the duty a provision sets.

    Input: the text of one paragraph or line.
    Output: the roles named before "shall", such as {"deployer"}.
    Why: one rule for every role and chapter, read from the Act's own sentences, so the
    tool needs no list of article numbers.
    """
    subject = _subject(text)
    return {r for r in get_args(Role) if re.search(rf"\b{r}s?\b", subject, re.IGNORECASE)}


def _refers_to(paragraph: Obligation, mine: list[str]) -> bool:
    """Tell whether a paragraph that names no role governs paragraphs that set the role's duties.

    Input: one paragraph and the citations of the role's paragraphs.
    Output: True for a paragraph such as "The information referred to in paragraphs 1 to
    4 shall be provided ..." when one of those paragraphs is the role's.
    Why: such a paragraph says how the role must carry out its duties, but its sentence
    names no role, so _roles alone would miss it.
    """
    subject = _subject(paragraph["text"])
    named = re.search(r"paragraphs? (\d+)(?: to (\d+))?", subject, re.IGNORECASE)
    if _roles(paragraph["text"]) or not named:
        return False
    article = paragraph["citation"].split("(")[0]
    first, last = int(named[1]), int(named[2] or named[1])
    return any(
        first <= int(re.search(r"\((\d+)", citation)[1]) <= last
        for citation in mine
        if citation.startswith(f"{article}(")
    )


def _articles(collection: Collection, chapter: str, section: str = "") -> dict[str, str]:
    """List the articles of one chapter (or one section of it) of the consolidated text.

    Input: the collection, the start of the chapter's title and, optionally, of the
    section's title.
    Output: {article number: article title} in number order, such as {"26": "Obligations of
    deployers ..."}.
    Why: the chapter title says which category the articles belong to, so the tool needs no
    article numbers of its own.
    """
    stored = collection.get(
        where={"$and": [{"version": VERSION}, {"unit_type": "article"}]}, include=["metadatas"]
    )
    articles = {
        m["number"]: m["title"]
        for m in stored["metadatas"]
        if m["chapter_title"].startswith(chapter) and m["section_title"].startswith(section)
    }
    return dict(
        sorted(articles.items(), key=lambda item: (int(re.match(r"\d+", item[0])[0]), item[0]))
    )


def _paragraphs(number: str, collection: Collection) -> list[Obligation]:
    """Split one article of the consolidated text into its numbered paragraphs.

    Input: the article number and the collection.
    Output: one obligation per numbered paragraph, such as "Article 50(3)", in order.
    Why: one article can set duties for several roles, one paragraph each; the whole
    article already comes one paragraph per line, in the Act's order.
    """
    article = lookup(f"Article {number}", VERSION, collection)
    return [
        {
            "citation": f"Article {number}({label[1]})",
            "title": article["title"],
            "located_in": article["located_in"],
            "text": line,
            "source_url": article["source_url"],
        }
        for line in article["text"].splitlines()
        if (label := re.match(r"(\d+[a-z]?)\. ", line))
    ]


def _article(number: str, collection: Collection) -> dict:
    """Fetch one whole article of the consolidated text.

    Input: the article number and the collection.
    Output: the article as lookup returns it, one paragraph per line.
    Why: an obligations article reads as a whole; its points make sense only together.
    """
    return lookup(f"Article {number}", VERSION, collection)


def _obligation(found: dict) -> Obligation:
    """Keep the fields of a looked-up unit that a client needs.

    Input: a unit from lookup.
    Output: its citation, title, chapter and section, text and link.
    Why: the version is always the consolidated one here, and the amendment status is noise
    in a list of duties.
    """
    return {key: found[key] for key in Obligation.__annotations__}
