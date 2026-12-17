"""Download the AI Act and parse it into citable units."""

import re
import urllib.request
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from ai_act_copilot.config import RAW_DIR, VERSIONS

# EUR-Lex shows scripts a bot check, so we fetch the same official documents from
# the Publications Office's Cellar service instead.
CELLAR_URL = "https://publications.europa.eu/resource/celex/{celex}"
HEADERS = {"Accept": "application/xhtml+xml", "Accept-Language": "eng"}

UNIT_KEYS = (
    "version",
    "unit_type",
    "number",
    "paragraph",
    "point",
    "title",
    "chapter",
    "section",
    "citation",
    "source_url",
    "amendment",
    "text",
)
# Class names in the Official Journal format (oj-*) and the consolidated format (the rest).
TITLE_CLASSES = {
    "oj-ti-art",
    "oj-doc-ti",
    "eli-title",
    "title-article-norm",
    "title-annex-1",
    "title-annex-2",
}
HEADING_CLASSES = {"oj-ti-grseq-1", "title-gr-seq-level-1", "title-gr-seq-level-2"}
WHOLE_UNIT_AMENDMENTS = {"inserted", "replaced"}
LABEL = re.compile(r"\(\w+\)|\d+[a-z]?(\.\d+)*")  # (a), (12), 1, 1a, 3.1
LEADING_NUMBER = re.compile(r"(\d+[a-z]?(?:\.\d+)*)\.\s")  # "1. ", "1a. ", "3.1. "


def download(celex: str) -> Path:
    """Save one version of the Act to data/raw, unless it is already there.

    Input: a CELEX id, such as "32024R1689".
    Output: the path of the saved XHTML file.
    Why: the raw file is our bronze copy, so we download it once and reuse it.
    """
    path = RAW_DIR / f"{celex}.html"
    if path.exists():
        return path
    request = urllib.request.Request(CELLAR_URL.format(celex=celex), headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    if not body.strip():
        raise RuntimeError(f"Empty response for {celex}: the server may be showing a bot check.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def parse_original(html: str) -> list[dict[str, str]]:
    """Split the Official Journal text into recital, article and annex units.

    Input: the raw XHTML of the Act as published.
    Output: one unit per recital, article paragraph or point, and annex point.
    Why: one chunk per legal unit gives exact citations such as "Article 6(1)".
    """
    return _parse(html, "original")


def parse_consolidated(html: str) -> list[dict[str, str]]:
    """Split the consolidated text into article and annex units, with amendment status.

    Input: the raw XHTML of the consolidated text (the Act with later amendments applied).
    Output: one unit per article paragraph or point and annex point, marked if amended.
    Why: answers must reflect the law as it stands now and say which parts were changed.
    """
    return _parse(html, "consolidated")


def _parse(html: str, version: str) -> list[dict[str, str]]:
    """Walk the page's recitals, articles and annexes and build a unit for each block.

    Input: raw XHTML and the version name ("original" or "consolidated").
    Output: the units in document order, each with its amendment status ("" if none).
    Why: both versions mark recitals, articles and annexes with the same ids
    (rct_N, art_N, anx_N), so one walk serves both.
    """
    soup = BeautifulSoup(html, "html.parser")
    # Footnote references: "(15)" in the Official Journal, "(<sup>*4</sup>)" when consolidated.
    for marker in soup.select('a > span.oj-note-tag, a[href^="#E"] > span.superscript'):
        marker.parent.decompose()
    for block in soup.find_all(["p", "td", "div"]):  # keep words in separate blocks apart
        block.append(" ")
    base_url = VERSIONS[version]["url"]
    units = []

    for div in soup.find_all("div", id=re.compile(r"^rct_\d+$")):
        number = div["id"].removeprefix("rct_")
        cells = div.find("tr").find_all("td", recursive=False)
        units.append(
            _unit(
                version=version,
                unit_type="recital",
                number=number,
                citation=f"Recital {number}",
                source_url=f"{base_url}#{div['id']}",
                text=_text(cells[-1]),
            )
        )

    for div in soup.find_all("div", id=re.compile(r"^art_\w+$")):
        number = div["id"].removeprefix("art_")
        chapter, section = _chapter_section(div)
        title = _text(div.find("div", id=f"{div['id']}.tit_1"))
        for block in _blocks(div):
            if block["paragraph"]:
                citation = f"Article {number}({block['paragraph']})"
            elif block["point"]:
                citation = f"Article {number}, point {block['point']}"
            else:
                citation = f"Article {number}"
            units.append(
                _unit(
                    version=version,
                    unit_type="article",
                    number=number,
                    paragraph=block["paragraph"],
                    point=block["point"],
                    title=title,
                    chapter=chapter,
                    section=section,
                    citation=citation,
                    source_url=f"{base_url}#{div['id']}",
                    amendment=_amendment(block),
                    text=_text(*block["elements"]),
                )
            )

    for div in soup.find_all("div", id=re.compile(r"^anx_\w+$")):
        number = div["id"].removeprefix("anx_")
        titles = div.find_all("p", class_=list(TITLE_CLASSES), recursive=False)
        for block in _blocks(div):
            parts = [f"Annex {number}"]
            parts += [f"Section {block['section']}"] if block["section"] else []
            parts += [f"point {block['point']}"] if block["point"] else []
            units.append(
                _unit(
                    version=version,
                    unit_type="annex",
                    number=number,
                    point=block["point"],
                    title=_text(titles[1]) if len(titles) > 1 else "",
                    citation=", ".join(parts),
                    source_url=f"{base_url}#{div['id']}",
                    amendment=_amendment(block),
                    text=_text(*block["elements"]),
                )
            )

    return units


def _blocks(container: Tag) -> list[dict]:
    """Group an article's or annex's direct children into paragraph, point and intro blocks.

    Input: an article or annex div; titles are skipped.
    Output: blocks with their paragraph number, point label, section, elements and the ▼ markers
    found between those elements (a marker just before a new block belongs to no block).
    Why: only direct children count, because amending articles quote other laws whose
    nested paragraph numbers would otherwise clash with the article's own.
    """
    blocks: list[dict] = []
    markers: list[Tag] = []
    section = heading_point = ""
    for child in container.find_all(recursive=False):
        if "modref" in child.get("class", []):
            markers.append(child)
            continue
        text = _text(child)
        if set(child.get("class", [])) & TITLE_CLASSES or not text:
            continue
        count = len(blocks)
        is_heading = bool(set(child.get("class", [])) & HEADING_CLASSES)
        label = _label(child)
        if paragraph := _paragraph_number(child):
            blocks.append(_block(paragraph=paragraph))
        elif is_heading and (match := re.match(r"Section (\w+)", text)):
            section, heading_point = match[1], ""
            blocks.append(_block(section=section))
        elif is_heading and (match := LEADING_NUMBER.match(text)):
            heading_point = match[1]
            blocks.append(_block(section=section, point=heading_point))
        elif (
            label
            and not (heading_point and label.startswith("("))
            and not (blocks and blocks[-1]["paragraph"])
        ):
            blocks.append(_block(section=section, point=label))
        if not blocks:
            blocks.append(_block(section=section))
        if len(blocks) == count:
            blocks[-1]["markers"] += markers
        markers = []
        blocks[-1]["elements"].append(child)
        blocks[-1]["has_body"] |= not is_heading
    # A heading directly followed by numbered points has no text of its own.
    return [block for block in blocks if block["has_body"]]


def _block(paragraph: str = "", point: str = "", section: str = "") -> dict:
    """Start an empty block.

    Input: the block's paragraph number, point label and section, if any.
    Output: a dict that _blocks fills with elements.
    Why: every block has the same keys, so the caller never checks for missing ones.
    """
    return {
        "paragraph": paragraph,
        "point": point,
        "section": section,
        "elements": [],
        "markers": [],
        "has_body": False,
    }


def _paragraph_number(element: Tag) -> str:
    """Read a numbered paragraph's number, such as "1" or "1a".

    Input: one child of an article.
    Output: the number, or "" if the element is not a numbered paragraph.
    Why: the Official Journal gives each paragraph a div id like "006.001"; the consolidated
    text puts it in a "no-parag" span. Quoted numbers such as "‘5" belong to another law.
    """
    if element.name != "div":
        return ""
    if re.fullmatch(r"\d{3}\.\d{3}", element.get("id", "")):
        match = LEADING_NUMBER.match(_text(element))
        return match[1] if match else str(int(element["id"].split(".")[1]))
    if span := element.find("span", class_="no-parag", recursive=False):
        number = _text(span).removesuffix(".")
        return number if re.fullmatch(r"\d+[a-z]?", number) else ""
    return ""


def _label(element: Tag) -> str:
    """Read a point's label, such as "(a)", "(12)", "1" or "3.1".

    Input: one child of an article or annex.
    Output: the label, or "" if the element is not a point.
    Why: points are laid out as a table or grid (label cell, text cell), or start with a number.
    """
    if element.name == "table":
        cells = element.find("tr").find_all("td", recursive=False)
        label = next((_text(cell) for cell in cells[:-1] if _text(cell)), "")
    elif "grid-list" in element.get("class", []):
        label = _text(element.find("div", class_="grid-list-column-1"))
    elif element.name == "div":
        match = LEADING_NUMBER.match(_text(element))
        label = match[1] if match else ""
    else:
        return ""
    label = label.removesuffix(".")
    return label if LABEL.fullmatch(label) else ""


def _amendment(block: dict) -> str:
    """Say how a later act changed this block.

    Input: one block of the consolidated text, with its elements and in-between ▼ markers.
    Output: "inserted" or "replaced" (whole unit), "amended" (only part of it changed),
    or "" (unchanged since 2024).
    Why: a ▼ marker covers the text up to the next one, so the marker before the block sets
    its status unless a marker inside it switches part of the text to another status.
    """
    previous = block["elements"][0].find_previous("p", class_="modref")
    before = _amendment_of(previous) if previous else ""
    nested = [m for e in block["elements"] for m in e.find_all("p", class_="modref")]
    inside = [_amendment_of(m) for m in block["markers"] + nested]
    if before in WHOLE_UNIT_AMENDMENTS and "" not in inside:
        return before
    if before in WHOLE_UNIT_AMENDMENTS or any(inside):
        return "amended"
    return ""


def _amendment_of(marker: Tag) -> str:
    """Read what one ▼ marker says about the text after it.

    Input: a "modref" paragraph holding the marker link.
    Output: "inserted", "replaced" or "deleted" for an amending act, "" for the base act.
    Why: the link title reads "32026R1744: REPLACED" for a change, "32024R1689" for the base act.
    """
    title = marker.a.get("title", "") if marker.a else ""
    return title.partition(": ")[2].lower()


def _chapter_section(element: Tag) -> tuple[str, str]:
    """Find the chapter and section an article sits in.

    Input: an article div.
    Output: (chapter, section), such as ("III", "1"), or empty strings.
    Why: the page nests articles inside divs with ids like "cpt_III.sct_1", which lets
    the agent filter search results by chapter.
    """
    for parent in element.parents:
        if match := re.fullmatch(r"cpt_(\w+)(?:\.sct_(\w+))?", parent.get("id", "")):
            return match[1], match[2] or ""
    return "", ""


def _unit(**fields: str) -> dict[str, str]:
    """Build a unit with every key in UNIT_KEYS.

    Input: the fields that apply to this unit.
    Output: a dict with all 12 keys; missing ones are "".
    Why: every chunk then has the same metadata, which ChromaDB filters rely on.
    """
    return {key: fields.get(key, "") for key in UNIT_KEYS}


def _text(*elements: Tag) -> str:
    """Join the visible text of the elements into one clean string.

    Input: one or more HTML elements.
    Output: their text with whitespace collapsed.
    Why: the page's text is split across many tags and line breaks.
    """
    return _clean(" ".join(element.get_text() for element in elements))


def _clean(text: str) -> str:
    """Tidy raw page text.

    Input: text taken from the page.
    Output: single-spaced text without amendment markers, deletion rules or empty brackets.
    Why: markers like "▼M1", rules like "—————" and the "( )" left by removed footnote
    references are layout, not law.
    """
    text = re.sub(r"\s*\(\s*\)", "", text)
    return " ".join(re.sub(r"▼\w*|—{2,}", " ", text).split())
