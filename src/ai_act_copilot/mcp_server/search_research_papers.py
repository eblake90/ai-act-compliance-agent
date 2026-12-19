"""The research tool: papers from arXiv on a topic around the Act."""

import re
import time
from typing import Annotated, TypedDict
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree

from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = {"atom": "http://www.w3.org/2005/Atom"}
PAUSE = 3.0  # arXiv's terms ask for no more than one request every three seconds
NOTE = (
    "Research papers from arXiv: preprints, often not peer reviewed. They are not the law: "
    "cite the Act itself for what it requires."
)
_last_request = 0.0


class Paper(TypedDict):
    title: str
    authors: list[str]
    published: str
    summary: str
    url: str


class Papers(TypedDict):
    papers: list[Paper]
    note: str


def search_research_papers(
    query: Annotated[
        str,
        Field(
            min_length=3,
            max_length=300,
            description='Two or three topic words; quote a phrase: "AI Act" emotion recognition.',
        ),
    ],
    max_results: Annotated[int, Field(ge=1, le=10, description="How many papers.")] = 5,
) -> Papers:
    """Find research papers on arXiv about a topic, such as how a rule of the Act works out.

    Input: topic words and how many papers to return (1-10).
    Output: the best-matching papers that contain every word and quoted phrase, with title,
    authors, publication date, summary and link, and a note that papers are research, not
    law. Few or no papers: try again with fewer words.
    Why: use it when the user asks what research says about a practice or a rule; the Act
    and its text come from the other tools.
    """
    # arXiv's own relevance order: sorting by date lets in recent papers that barely match
    found = _fetch({"search_query": _terms(query), "max_results": max_results})
    feed = ElementTree.fromstring(found)
    papers = [_paper(entry) for entry in feed.findall("atom:entry", ATOM)]
    return {"papers": papers, "note": NOTE}


def _terms(query: str) -> str:
    """Write the query in arXiv's search syntax: every word and quoted phrase must appear.

    Input: the query, such as '"AI Act" emotion recognition'.
    Output: 'all:"AI Act" AND all:emotion AND all:recognition'.
    Why: "all:AI AND all:Act" also matches any paper with "act" in it, so a phrase must stay
    whole; any other quotes or brackets would be read as arXiv syntax, so only words are kept.
    """
    terms = []
    for phrase, word in re.findall(r'"([^"]+)"|([\w-]+)', query):
        words = " ".join(re.findall(r"[\w-]+", phrase))
        terms.append(f'all:"{words}"' if phrase else f"all:{word}")
    return " AND ".join(terms)


def _fetch(parameters: dict) -> bytes:
    """Ask the arXiv API once, waiting first if the last request was under three seconds ago.

    Input: the query parameters.
    Output: the Atom feed arXiv returns, as bytes.
    Why: one place for the network call keeps to arXiv's rate limit and turns a failure into
    a message the agent can pass on.
    """
    global _last_request
    time.sleep(max(0.0, _last_request + PAUSE - time.monotonic()))
    request = Request(
        f"{ARXIV_API}?{urlencode(parameters)}", headers={"User-Agent": "ai-act-copilot"}
    )
    try:
        with urlopen(request, timeout=20) as response:
            return response.read()
    except (URLError, TimeoutError) as error:
        raise ToolError(f"arXiv could not be reached ({error}); answer without papers.") from error
    finally:
        _last_request = time.monotonic()


def _paper(entry: ElementTree.Element) -> Paper:
    """Read one paper from an Atom entry.

    Input: an <entry> element of arXiv's feed.
    Output: the paper's title, authors, date (YYYY-MM-DD), summary and https link.
    Why: the agent needs plain fields, not the feed's XML.
    """
    return {
        "title": _line(entry, "title"),
        "authors": [_line(author, "name") for author in entry.findall("atom:author", ATOM)],
        "published": _line(entry, "published")[:10],
        "summary": _line(entry, "summary"),
        "url": _line(entry, "id").replace("http://", "https://", 1),
    }


def _line(element: ElementTree.Element, tag: str) -> str:
    """Return the text of one child tag on a single line.

    Input: an element of the feed and a child tag, such as "title".
    Output: the child's text with its line breaks and runs of spaces collapsed, or "".
    Why: the feed wraps titles and summaries over several lines.
    """
    return " ".join(element.findtext(f"atom:{tag}", "", ATOM).split())
