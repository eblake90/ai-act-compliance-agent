"""Download the AI Act and parse it into citable units."""

import logging
import re
import urllib.request
from collections import Counter
from pathlib import Path

from bs4 import BeautifulSoup, Tag

from ai_act_copilot.config import RAW_DIR, VERSIONS

logger = logging.getLogger(__name__)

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
    "chapter_title",
    "section",
    "section_title",
    "citation",
    "source_url",
    "amendment",
    "text",
    "footnotes",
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
ACRONYMS = {"AI", "EU"}  # kept in capitals when an ALL-CAPS chapter name is put in sentence case
LABEL = re.compile(r"\(\w+\)|\d+[a-z]?(\.\d+)*")  # (a), (12), 1, 1a, 3.1
LEADING_NUMBER = re.compile(r"(\d+[a-z]?(?:\.\d+)*)\.\s")  # "1. ", "1a. ", "3.1. "
UNIT_BOX = re.compile(r"^(rct|art|anx)_\w+$")  # ids of recital, article and annex divs
# Footnote references: "(15)" in the Official Journal, "(<sup>*4</sup>)" when consolidated.
FOOTNOTE_MARKERS = 'a > span.oj-note-tag, a[href^="#E"] > span.superscript'
FOOTNOTES = ".oj-note, .footnote"
# Text outside recitals, articles and annexes, by kind; the first selector that matches wins.
OUTSIDE_KINDS = {
    "footnotes": FOOTNOTES,
    "citations": "[id^=cit_] *",
    "preamble lines": "[id^=pbl_] *",
    "signature lines": ".oj-signatory",
    "closing lines": "[id^=fnp_] *",
    "title lines": ".oj-doc-ti, [class^=title-doc]",
    "disclaimer": ".disclaimer",
    "amending acts": ".hd-modifiers, [class^=title-fam], [class^=toc-]",
    "amendment list headings and markers": "[class^=hd-toc], .arrow",
    "page header and footer lines": "[class^=oj-hd], .reference, .oj-separator ~ p",
}
# Kinds kept in the document information unit; the other kinds are left out.
DOCUMENT_KINDS = {"citations", "closing lines", "title lines", "disclaimer", "amending acts"}
CARRIED_HEADINGS = "[id^=cpt_] *"  # chapter and section names, kept on each article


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


def left_out(html: str) -> Counter[str]:
    """Count the blocks of text that are not turned into units, by kind.

    Input: raw XHTML of either version.
    Output: block counts per kind, such as {"preamble lines": 3, "signature lines": 6, ...};
    text that fits no known kind is counted as "other" and logged as a warning.
    Why: shows on every run that only text with no obligations in it (preamble formulas,
    signatures, page headers) is left out, and flags new page layout that might hide law text.
    Footnotes cited from a unit, including the document information unit, are kept with it.
    """
    soup = BeautifulSoup(html, "html.parser")
    blocks = [block for block in _outside_blocks(soup) if _kind(block) not in DOCUMENT_KINDS]
    cited = {_note_id(marker) for marker in soup.select(FOOTNOTE_MARKERS)}
    cited -= {_note_id(marker) for block in blocks for marker in block.select(FOOTNOTE_MARKERS)}
    kinds: Counter[str] = Counter()
    for block in blocks:
        if block.css.match(FOOTNOTES) and block.a and block.a.get("id") in cited:
            continue
        kinds[_kind(block)] += 1
    if kinds["other"]:
        logger.warning(
            "%d blocks of text are of no known kind; the page layout may have changed.",
            kinds["other"],
        )
    return kinds


def _parse(html: str, version: str) -> list[dict[str, str]]:
    """Walk the page's recitals, articles and annexes and build a unit for each block.

    Input: raw XHTML and the version name ("original" or "consolidated").
    Output: the units in document order, each with its amendment status ("" if none).
    Why: both versions mark recitals, articles and annexes with the same ids
    (rct_N, art_N, anx_N), so one walk serves both.
    """
    soup = BeautifulSoup(html, "html.parser")
    notes = _footnotes(soup)
    # Swap each footnote reference for an empty tag that remembers which footnote it points to,
    # so the unit's text keeps only the Act's wording and the unit can still carry the note.
    for marker in soup.select(FOOTNOTE_MARKERS):
        marker.parent.replace_with(soup.new_tag("sup", attrs={"data-note": _note_id(marker)}))
    for block in soup.find_all(["p", "td", "div"]):  # keep words in separate blocks apart
        block.append(" ")
    base_url = VERSIONS[version]["url"]
    units = []

    document = [block for block in _outside_blocks(soup) if _kind(block) in DOCUMENT_KINDS]
    lines = dict.fromkeys(filter(None, (_document_line(block) for block in document)))
    if lines:
        units.append(
            _unit(
                version=version,
                unit_type="document",
                title="Title, legal basis and status",
                citation="Regulation (EU) 2024/1689",
                source_url=base_url,
                text="\n".join(lines),
                footnotes=_cited(notes, *document),
            )
        )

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
                footnotes=_cited(notes, cells[-1]),
            )
        )

    for div in soup.find_all("div", id=re.compile(r"^art_\w+$")):
        number = div["id"].removeprefix("art_")
        chapter, chapter_title, section, section_title = _chapter_section(div)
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
                    chapter_title=chapter_title,
                    section=section,
                    section_title=section_title,
                    citation=citation,
                    source_url=f"{base_url}#{div['id']}",
                    amendment=_amendment(block),
                    text=_text(*block["elements"]),
                    footnotes=_cited(notes, *block["elements"]),
                )
            )

    for div in soup.find_all("div", id=re.compile(r"^anx_\w+$")):
        number = div["id"].removeprefix("anx_")
        titles = div.find_all("p", class_=list(TITLE_CLASSES), recursive=False)
        annex_title = _text(titles[1]) if len(titles) > 1 else ""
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
                    title=" - ".join(filter(None, [annex_title, block["heading"]])),
                    section=block["section"],
                    citation=", ".join(parts),
                    source_url=f"{base_url}#{div['id']}",
                    amendment=_amendment(block),
                    text=_text(*block["elements"]),
                    footnotes=_cited(notes, *block["elements"]),
                )
            )

    return units


def _outside_blocks(soup: BeautifulSoup) -> list[Tag]:
    """List the blocks of text outside recitals, articles and annexes, in page order.

    Input: the parsed page.
    Output: the innermost paragraphs and cells that have text, without the chapter and section
    headings (those are carried on each article).
    Why: the same blocks feed the document information unit and the left-out report, so the
    two always add up to everything outside the units.
    """
    return [
        block
        for block in soup.find_all(["p", "td", "li"])
        if not block.find(["p", "td", "li"])
        and _text(block)
        and not block.css.match(CARRIED_HEADINGS)
        and not block.find_parent("div", id=UNIT_BOX)
    ]


def _kind(block: Tag) -> str:
    """Name the kind of a block of text outside recitals, articles and annexes.

    Input: one block from _outside_blocks.
    Output: a key of OUTSIDE_KINDS, such as "citations", or "other" if none matches.
    Why: one classification decides both what the document unit keeps and what is left out.
    """
    return next((kind for kind, css in OUTSIDE_KINDS.items() if block.css.match(css)), "other")


def _document_line(block: Tag) -> str:
    """Turn one block kept for the document information unit into a line of its text.

    Input: a block whose kind is in DOCUMENT_KINDS.
    Output: its text; for the amendment list, one line per amending act, such as "Amended by:
    REGULATION (EU) 2026/1744 ... of 8 July 2026 (OJ L 1744, 24.7.2026, p. 1)"; "" for the
    list's other cells, which that line already holds.
    Why: the list is a table whose cells mean little apart, so each row is read as one line.
    """
    if block.css.match("[class^=title-fam]"):
        number, page, date = (
            _text(cell) for cell in block.find_parent("tr").select("[class^=toc-]")
        )
        return f"Amended by: {_text(block)} (OJ {number}, {date}, p. {page})"
    if block.css.match(".hd-modifiers, [class^=toc-]"):
        return ""
    return _text(block)


def _footnotes(soup: BeautifulSoup) -> dict[str, str]:
    """Collect the footnotes printed below the Act's text.

    Input: the parsed page.
    Output: footnote text by the id its references point to, such as {"ntr7-...": "Regulation
    (EU) 2016/679 ... (General Data Protection Regulation) (OJ L 119, 4.5.2016, p. 1)."}.
    Why: footnotes give the full title of acts the text names only by number; footnotes inside
    an article (in text it quotes) are part of that article's text already, so are skipped.
    """
    notes = {}
    for note in soup.select(FOOTNOTES):
        if note.a and not note.find_parent("div", id=UNIT_BOX):
            notes[note.a.get("id")] = re.sub(r"^\(\s*[\w*]+\s*\)\s*", "", _text(note))
    return notes


def _note_id(marker: Tag) -> str:
    """Read which footnote a reference points to.

    Input: the label span of a footnote reference, inside its link.
    Output: the footnote's id, such as "ntr7-L_202401689EN.000101-E0007" or "E0001".
    Why: in both formats the reference link's href is "#" plus the footnote's own link id.
    """
    return marker.parent.get("href", "").removeprefix("#")


def _cited(notes: dict[str, str], *elements: Tag) -> str:
    """Join the footnotes that the elements refer to.

    Input: all footnotes by id, and the HTML elements of one unit.
    Output: the footnote texts in order of reference, separated by " | ", or "" if none.
    Why: the unit keeps the Act's wording as it is, and carries its notes separately.
    """
    ids = [sup["data-note"] for element in elements for sup in element.select("sup[data-note]")]
    return " | ".join(dict.fromkeys(notes[id_] for id_ in ids if id_ in notes))


def _blocks(container: Tag) -> list[dict]:
    """Group an article's or annex's direct children into paragraph, point and intro blocks.

    Input: an article or annex div; titles are skipped.
    Output: blocks with their paragraph number, point label, section, elements, the ▼ markers
    found between those elements (a marker just before a new block belongs to no block) and
    the headings above them.
    Why: only direct children count, because amending articles quote other laws whose
    nested paragraph numbers would otherwise clash with the article's own. Headings are kept
    because a point such as "3.1" means little without "Quality management system" above it.
    """
    blocks: list[dict] = []
    markers: list[Tag] = []
    section = heading_point = section_title = point_title = ""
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
            section, heading_point, section_title, point_title = match[1], "", text, ""
            blocks.append(_block(section=section))
        elif is_heading and (match := LEADING_NUMBER.match(text)):
            heading_point, point_title = match[1], text[match.end() :].removesuffix(".")
            blocks.append(_block(section=section, point=heading_point, heading=section_title))
        elif (
            label
            and not (heading_point and label.startswith("("))
            and not (blocks and blocks[-1]["paragraph"])
        ):
            heading = " - ".join(filter(None, [section_title, point_title]))
            blocks.append(_block(section=section, point=label, heading=heading))
        elif is_heading and section_title and not heading_point:  # section name on its own line
            section_title = f"{section_title} {text}"
        if not blocks:
            blocks.append(_block(section=section))
        if len(blocks) == count:
            blocks[-1]["markers"] += markers
        markers = []
        blocks[-1]["elements"].append(child)
        blocks[-1]["has_body"] |= not is_heading
    # A heading directly followed by numbered points has no text of its own.
    return [block for block in blocks if block["has_body"]]


def _block(paragraph: str = "", point: str = "", section: str = "", heading: str = "") -> dict:
    """Start an empty block.

    Input: the block's paragraph number, point label, section and the headings above it, if any.
    Output: a dict that _blocks fills with elements.
    Why: every block has the same keys, so the caller never checks for missing ones.
    """
    return {
        "paragraph": paragraph,
        "point": point,
        "section": section,
        "heading": heading,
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


def _chapter_section(element: Tag) -> tuple[str, str, str, str]:
    """Find the chapter and section an article sits in, with their names.

    Input: an article div.
    Output: (chapter, chapter name, section, section name), such as
    ("III", "High-risk AI systems", "1", "Classification of AI systems as high-risk"),
    or empty strings.
    Why: the page nests articles inside divs with ids like "cpt_III.sct_1"; the numbers let
    the agent filter by chapter and the names let it match and quote "high-risk AI systems".
    """
    chapter = chapter_title = section = section_title = ""
    for parent in element.parents:
        if match := re.fullmatch(r"cpt_(\w+)(?:\.sct_(\w+))?", parent.get("id", "")):
            if match[2]:
                section, section_title = match[2], _division_title(parent)
            else:
                chapter, chapter_title = match[1], _division_title(parent)
    return chapter, chapter_title, section, section_title


def _division_title(division: Tag) -> str:
    """Read the name of a chapter or section.

    Input: a chapter or section div, such as the one with id "cpt_III".
    Output: its name, such as "High-risk AI systems", or "" if it has none.
    Why: the Official Journal puts the name in a "<id>.tit_1" div, the consolidated text in a
    "title-division-2" paragraph. Chapter names are printed in capitals, which we turn into
    sentence case (keeping "AI" and "EU") so they read like section names in answers.
    """
    title = division.find("div", id=f"{division['id']}.tit_1", recursive=False)
    title = title or division.find("p", class_="title-division-2", recursive=False)
    text = _text(title) if title else ""
    if not text.isupper():
        return text
    words = [w if w.strip(",.") in ACRONYMS else w.lower() for w in text.split()]
    return " ".join(words)[:1].upper() + " ".join(words)[1:]


def _unit(**fields: str) -> dict[str, str]:
    """Build a unit with every key in UNIT_KEYS.

    Input: the fields that apply to this unit.
    Output: a dict with every key in UNIT_KEYS; missing ones are "".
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
    Output: single-spaced text without amendment markers, deletion rules, empty brackets or
    spaces before a comma or full stop.
    Why: markers like "▼M1", rules like "—————" and the "( )" or " ," left by removed footnote
    references are layout, not law.
    """
    text = re.sub(r"\s*\(\s*\)", "", text)
    text = " ".join(re.sub(r"▼\w*|—{2,}", " ", text).split())
    return re.sub(r" (?=[,.])", "", text)
