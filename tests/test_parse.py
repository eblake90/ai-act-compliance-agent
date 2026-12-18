from ai_act_copilot.ingestion.parse import left_out, parse_consolidated, parse_original


def point(label: str, text: str) -> str:
    """Return the HTML of one labelled point, laid out as a table as in the official text."""
    return (
        f'<table><tbody><tr><td><p class="oj-normal">{label}</p></td>'
        f'<td><p class="oj-normal">{text}</p></td></tr></tbody></table>'
    )


def grid_point(label: str, text: str) -> str:
    """Return the HTML of one labelled point, laid out as a grid as in the consolidated text."""
    return (
        '<div class="grid-container grid-list">'
        f'<div class="list grid-list-column-1"><span>{label} </span></div>'
        f'<div class="grid-list-column-2"><p class="norm">{text}</p></div></div>'
    )


def paragraph(number: str, text: str) -> str:
    """Return the HTML of one numbered paragraph, as in the consolidated text."""
    return (
        f'<div class="norm"><span class="no-parag">{number}.  </span>'
        f'<div class="norm inline-element">{text}</div></div>'
    )


def modref(title: str, marker: str = "▼M1", rule: str = "") -> str:
    """Return the HTML of one ▼ amendment marker whose link title names the amending act."""
    return f'<p class="modref"><a title="{title}">{marker}</a>{rule}</p>'


def article(number: str, body: str) -> str:
    """Wrap paragraphs in a consolidated-text article with its number and title."""
    return (
        f'<div class="eli-subdivision" id="art_{number}">'
        f'<p class="title-article-norm">Article {number}</p>'
        f'<div class="eli-title" id="art_{number}.tit_1">'
        f'<p class="stitle-article-norm">Title of {number}</p></div>{body}</div>'
    )


def by_citation(units: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Index units by citation, so tests can check order and look units up by name."""
    return {unit["citation"]: unit for unit in units}


def test_original_recital():
    """A recital becomes one unit holding only its text, without the "(12)" label."""
    html = (
        '<div class="eli-subdivision" id="rct_12">'
        + point("(12)", "The notion of AI system.")
        + "</div>"
    )

    [unit] = parse_original(html)

    assert unit["unit_type"] == "recital"
    assert unit["number"] == "12"
    assert unit["citation"] == "Recital 12"
    assert unit["text"] == "The notion of AI system."


def test_original_article_paragraphs():
    """Each numbered paragraph is one unit with its title, chapter, section and link."""
    html = (
        """
    <div id="cpt_III"><div id="cpt_III.sct_1">
      <div class="eli-subdivision" id="art_6">
        <p class="oj-ti-art">Article 6</p>
        <div class="eli-title" id="art_6.tit_1">
          <p class="oj-sti-art">Classification rules for high-risk AI systems</p>
        </div>
        <div id="006.001">
          <p class="oj-normal">1. An AI system shall be high-risk where:</p>
          """
        + point("(a)", "it is a safety component;")
        + """
        </div>
        <div id="006.002">
          <p class="oj-normal">2. AI systems referred to in Annex III shall be high-risk.</p>
        </div>
      </div>
    </div></div>
    """
    )

    units = parse_original(html)

    assert [u["citation"] for u in units] == ["Article 6(1)", "Article 6(2)"]
    first = units[0]
    assert first["title"] == "Classification rules for high-risk AI systems"
    assert (first["chapter"], first["section"], first["paragraph"]) == ("III", "1", "1")
    assert first["source_url"].endswith("/oj/eng#art_6")
    assert "(a) it is a safety component;" in first["text"]


def test_original_nested_quoted_ids_ignored():
    """Paragraph ids quoted from other laws stay inside the paragraph that quotes them."""
    html = """
    <div class="eli-subdivision" id="art_108">
      <p class="oj-ti-art">Article 108</p>
      <div class="eli-title" id="art_108.tit_1"><p class="oj-sti-art">Amendments</p></div>
      <div id="108.001">
        <p class="oj-normal">1. Regulation (EU) 2018/1139 is amended as follows:</p>
        <div><div id="005.004"><p class="oj-normal">4. Quoted paragraph of another law.</p></div></div>
      </div>
    </div>
    """

    units = parse_original(html)

    assert [u["citation"] for u in units] == ["Article 108(1)"]
    assert "Quoted paragraph" in units[0]["text"]


def test_original_article_without_paragraphs_split_by_points():
    """An article with no numbered paragraphs is split into its intro and one unit per point."""
    html = (
        '<div class="eli-subdivision" id="art_3"><p class="oj-ti-art">Article 3</p>'
        '<div class="eli-title" id="art_3.tit_1"><p class="oj-sti-art">Definitions</p></div>'
        '<p class="oj-normal">The following definitions apply:</p>'
        + point("(1)", "‘AI system’ means a machine-based system;")
        + point("(2)", "‘risk’ means the combination of probability and severity;")
        + "</div>"
    )

    units = by_citation(parse_original(html))

    assert list(units) == ["Article 3", "Article 3, point (1)", "Article 3, point (2)"]
    assert units["Article 3, point (1)"]["point"] == "(1)"
    assert units["Article 3, point (1)"]["text"] == "(1) ‘AI system’ means a machine-based system;"


def test_original_annex_points():
    """Annex points become units that carry the annex title, not the "ANNEX III" heading."""
    html = (
        '<div class="eli-container" id="anx_III">'
        '<p class="oj-doc-ti">ANNEX III</p>'
        '<p class="oj-doc-ti">High-risk AI systems referred to in Article 6(2)</p>'
        '<p class="oj-normal">High-risk AI systems are those listed in any of these areas:</p>'
        + point("1.", "Biometrics.")
        + point("2.", "Critical infrastructure.")
        + "</div>"
    )

    units = by_citation(parse_original(html))

    assert list(units) == ["Annex III", "Annex III, point 1", "Annex III, point 2"]
    assert all(
        u["title"] == "High-risk AI systems referred to in Article 6(2)" for u in units.values()
    )
    assert units["Annex III, point 2"]["text"] == "2. Critical infrastructure."


def test_consolidated_article_paragraphs():
    """Consolidated paragraphs and grid points parse like the original, with the right link."""
    html = article(
        "6",
        paragraph("1", "<p>High-risk where:</p>" + grid_point("(a)", "it is a safety component;"))
        + paragraph("2", "AI systems in Annex III are high-risk."),
    )

    units = parse_consolidated(html)

    assert [u["citation"] for u in units] == ["Article 6(1)", "Article 6(2)"]
    assert units[0]["text"] == "1. High-risk where: (a) it is a safety component;"
    assert units[0]["source_url"].endswith("/2026-07-27/eng#art_6")


def test_consolidated_inserted_article():
    """An article added by a later act, such as 4a, is marked "inserted"."""
    html = modref("32026R1744: INSERTED") + article("4a", paragraph("1", "Bias detection."))

    [unit] = parse_consolidated(html)

    assert unit["number"] == "4a"
    assert unit["citation"] == "Article 4a(1)"
    assert unit["amendment"] == "inserted"


def test_consolidated_replaced_then_base():
    """A "replaced" marker covers only the paragraphs up to the next base-act marker."""
    html = article(
        "10",
        paragraph("1", "Unchanged.")
        + modref("32026R1744: REPLACED")
        + paragraph("2", "Replaced text.")
        + modref("32024R1689", marker="▼B")
        + paragraph("3", "Original text again."),
    )

    units = parse_consolidated(html)

    assert [u["amendment"] for u in units] == ["", "replaced", ""]


def test_consolidated_deleted_marker_not_text():
    """A deletion marker adds no unit and leaves no ▼ or ——— marks in the text."""
    html = article(
        "10",
        paragraph("4", "Kept.")
        + modref("32026R1744: DELETED", rule=" —————")
        + modref("32024R1689", marker="▼B")
        + paragraph("6", "Also kept."),
    )

    units = parse_consolidated(html)

    assert [u["citation"] for u in units] == ["Article 10(4)", "Article 10(6)"]
    assert not any("—" in u["text"] or "▼" in u["text"] for u in units)


def test_consolidated_annex_points():
    """Consolidated annex points carry the annex title, not the "ANNEX III" heading."""
    html = (
        '<div id="anx_III">'
        '<p class="title-annex-1">ANNEX III</p>'
        '<p class="title-annex-2">High-risk AI systems referred to in Article 6(2)</p>'
        '<p class="norm">High-risk AI systems are those listed in any of these areas:</p>'
        + grid_point("1.", "Biometrics.")
        + grid_point("2.", "Critical infrastructure.")
        + "</div>"
    )

    units = by_citation(parse_consolidated(html))

    assert list(units) == ["Annex III", "Annex III, point 1", "Annex III, point 2"]
    assert (
        units["Annex III, point 1"]["title"] == "High-risk AI systems referred to in Article 6(2)"
    )


def test_consolidated_partly_changed_paragraphs_are_amended():
    """A paragraph that mixes base text and amended text is "amended", not inserted or replaced."""
    html = article(
        "5",
        paragraph(
            "1",
            "<p>Prohibited:</p>"
            + grid_point("(a)", "base point;")
            + modref("32026R1744: INSERTED")
            + grid_point("(b)", "inserted point;"),
        )
        + modref("32026R1744: REPLACED")
        + paragraph(
            "2",
            "<p>Replaced intro:</p>"
            + modref("32024R1689", marker="▼B")
            + grid_point("(a)", "base point;"),
        ),
    )

    units = parse_consolidated(html)

    assert [u["amendment"] for u in units] == ["amended", "amended"]


def test_consolidated_marker_between_parts_of_a_paragraph():
    """A ▼ marker between two parts of one paragraph marks it "amended"; the next starts clean."""
    html = article(
        "11",
        paragraph("1", "Base sentence.")
        + modref("32026R1744: REPLACED")
        + '<p class="norm">Replaced sentence.</p>'
        + modref("32024R1689", marker="▼B")
        + paragraph("2", "Base paragraph."),
    )

    units = parse_consolidated(html)

    assert [u["citation"] for u in units] == ["Article 11(1)", "Article 11(2)"]
    assert [u["amendment"] for u in units] == ["amended", ""]
    assert units[0]["text"] == "1. Base sentence. Replaced sentence."


def test_original_recital_carries_its_footnote():
    """A recital keeps the Act's wording and carries the footnote it refers to."""
    marker = '<a id="ntc7-X" href="#ntr7-X">(<span class="oj-super oj-note-tag">7</span>)</a>'
    html = (
        '<div id="rct_10"><table><tr><td><p>(10)</p></td>'
        f"<td><p>Regulation (EU) 2016/679 {marker}, applies.</p></td></tr></table></div>"
        '<p class="oj-note"><a id="ntr7-X" href="#ntc7-X">(<span class="oj-super">7</span>)</a>'
        " Regulation (EU) 2016/679 (General Data Protection Regulation).</p>"
    )

    [unit] = parse_original(html)

    assert unit["text"] == "Regulation (EU) 2016/679, applies."
    assert unit["footnotes"] == "Regulation (EU) 2016/679 (General Data Protection Regulation)."


def test_consolidated_unit_carries_its_footnote():
    """In consolidated text the reference and its brackets go and the footnote is carried."""
    footnote = '(<a href="#E0001" id="src.E0001"><span class="superscript">*1</span></a>)'
    html = article("102", paragraph("1", f"Regulation (EU) 2019/881 {footnote}, applies."))
    html += (
        '<p class="footnote">(<a href="#src.E0001" id="E0001"><span class="superscript">*1</span>'
        "</a>) Regulation (EU) 2019/881 (Cybersecurity Act) (OJ L 151).</p>"
    )

    [unit] = parse_consolidated(html)

    assert unit["text"] == "1. Regulation (EU) 2019/881, applies."
    assert unit["footnotes"] == "Regulation (EU) 2019/881 (Cybersecurity Act) (OJ L 151)."


def test_consolidated_quoted_paragraph_stays_with_intro():
    """A quoted paragraph of another law, numbered like "‘5.", is not a paragraph of the Act."""
    html = article(
        "105",
        '<p class="norm">In Article 8, the following paragraph is added:</p>'
        + paragraph("‘5", "Quoted text.’"),
    )

    units = parse_consolidated(html)

    assert [u["citation"] for u in units] == ["Article 105"]
    assert units[0]["text"].endswith("‘5. Quoted text.’")


def test_annex_headings_carried_into_points():
    """Section and numbered headings with no text of their own reach the points under them."""
    html = (
        '<div id="anx_VII">'
        '<p class="oj-doc-ti">ANNEX VII</p>'
        '<p class="oj-doc-ti">Conformity assessment</p>'
        '<p class="oj-ti-grseq-1">Section A</p>'
        '<p class="oj-ti-grseq-1">Procedure</p>'
        '<p class="oj-ti-grseq-1">3. Quality management system</p>'
        + point("3.1.", "The application shall include the name of the provider.")
        + "</div>"
    )

    [unit] = parse_original(html)

    assert unit["citation"] == "Annex VII, Section A, point 3.1"
    assert unit["section"] == "A"
    assert (
        unit["title"] == "Conformity assessment - Section A Procedure - Quality management system"
    )


def test_chapter_and_section_names():
    """Articles carry chapter and section names; ALL-CAPS chapter names become sentence case."""
    original = (
        '<div id="cpt_III">'
        '<div class="eli-title" id="cpt_III.tit_1"><p>HIGH-RISK AI SYSTEMS</p></div>'
        '<div id="cpt_III.sct_1">'
        '<div class="eli-title" id="cpt_III.sct_1.tit_1">'
        "<p>Classification of AI systems as high-risk</p></div>"
        '<div class="eli-subdivision" id="art_6"><p class="oj-ti-art">Article 6</p>'
        '<div class="eli-title" id="art_6.tit_1"><p>Classification rules</p></div>'
        '<div id="006.001"><p class="oj-normal">1. Text.</p></div></div></div></div>'
    )
    consolidated = (
        '<div id="cpt_IV"><p class="title-division-1">CHAPTER IV</p>'
        '<p class="title-division-2">TRANSPARENCY OBLIGATIONS FOR EU AI SYSTEMS</p>'
        + article("50", paragraph("1", "Text."))
        + "</div>"
    )

    [orig] = parse_original(original)
    [cons] = parse_consolidated(consolidated)

    assert orig["chapter_title"] == "High-risk AI systems"
    assert orig["section_title"] == "Classification of AI systems as high-risk"
    assert cons["chapter_title"] == "Transparency obligations for EU AI systems"
    assert cons["section_title"] == ""


def test_left_out_counts_text_outside_recitals_articles_and_annexes():
    """Only text no unit keeps is counted: not headings, document lines or cited footnotes."""
    marker = '<a href="#ntr2-X">(<span class="oj-note-tag">2</span>)</a>'
    html = (
        '<div id="tit_1"><p class="oj-doc-ti">REGULATION (EU) 2024/1689</p></div>'
        '<div id="pbl_1"><p class="oj-normal">THE EUROPEAN PARLIAMENT,</p>'
        '<div id="cit_1"><p class="oj-normal">Having regard to the Treaty,</p></div>'
        '<div id="rct_1"><table><tr><td><p>(1)</p></td>'
        f"<td><p>Recital {marker}.</p></td></tr></table></div>"
        "</div>"
        '<div id="enc_1"><div id="cpt_I"><p class="oj-ti-section-1">CHAPTER I</p>'
        + article("1", paragraph("1", "Text."))
        + '</div></div><div id="fnp_1"><p class="oj-normal">Done at Brussels.</p>'
        '<p class="oj-signatory">R. METSOLA</p></div>'
        '<p class="oj-note"><a id="ntr1-X">(1)</a> OJ C 517, 22.12.2021, p. 56.</p>'
        '<p class="oj-note"><a id="ntr2-X">(2)</a> Regulation (EU) 2016/679.</p>'
    )

    assert left_out(html) == {"preamble lines": 1, "signature lines": 1, "footnotes": 1}


def test_original_document_unit_holds_title_legal_basis_and_closing():
    """Title, citations and closing lines form one document unit; formulas and names do not."""
    marker = '<a href="#ntr1-X">(<span class="oj-note-tag">1</span>)</a>'
    html = (
        '<div id="tit_1"><p class="oj-doc-ti">REGULATION (EU) 2024/1689</p>'
        '<p class="oj-doc-ti">of 13 June 2024</p></div>'
        '<div id="pbl_1"><p class="oj-normal">THE EUROPEAN PARLIAMENT,</p>'
        f'<div id="cit_1"><p class="oj-normal">Having regard to the opinion {marker},</p></div>'
        '</div><div id="fnp_1"><p class="oj-normal">This Regulation shall be binding.</p>'
        '<p class="oj-normal">Done at Brussels, 13 June 2024.</p>'
        '<p class="oj-signatory">R. METSOLA</p></div>'
        '<p class="oj-note"><a id="ntr1-X">(1)</a> OJ C 517, 22.12.2021, p. 56.</p>'
    )

    [unit] = parse_original(html)

    assert unit["unit_type"] == "document"
    assert unit["citation"] == "Regulation (EU) 2024/1689"
    assert unit["title"] == "Title, legal basis and status"
    assert unit["text"].splitlines() == [
        "REGULATION (EU) 2024/1689",
        "of 13 June 2024",
        "Having regard to the opinion,",
        "This Regulation shall be binding.",
        "Done at Brussels, 13 June 2024.",
    ]
    assert unit["footnotes"] == "OJ C 517, 22.12.2021, p. 56."


def test_consolidated_document_unit_holds_disclaimer_title_and_amending_act():
    """The amending act's table row becomes one line and the repeated title is kept once."""
    title = '<p class="title-doc-first">REGULATION (EU) 2024/1689</p>'
    html = (
        '<p class="disclaimer">This text has no legal effect.</p>'
        f"<table><tr><td>{title}</td></tr></table>"
        '<p class="hd-modifiers">Amended by:</p><table>'
        '<tr><td><p class="hd-toc-2">No</p></td><td><p class="hd-toc-3">page</p></td></tr>'
        '<tr><td><p class="arrow">►M1</p></td>'
        '<td><p class="title-fam-member-star">REGULATION (EU) 2026/1744 of 8 July 2026</p></td>'
        '<td><p class="toc-1">L 1744</p></td><td><p class="toc-2">1</p></td>'
        '<td><p class="toc-2">24.7.2026</p></td></tr></table>'
        f'<div id="tit_1">{title}</div>'
        '<div id="fnp_1"><p class="norm">This Regulation shall be binding.</p></div>'
    )

    [unit] = parse_consolidated(html)

    assert unit["text"].splitlines() == [
        "This text has no legal effect.",
        "REGULATION (EU) 2024/1689",
        "Amended by: REGULATION (EU) 2026/1744 of 8 July 2026 (OJ L 1744, 24.7.2026, p. 1)",
        "This Regulation shall be binding.",
    ]
    assert left_out(html) == {"amendment list headings and markers": 3}


def longer_than(characters: int):
    """Stand in for the model's length check: a unit is too long past this many characters."""
    return lambda unit: len(unit["text"]) > characters


LONG_PARAGRAPH = (
    '<div id="art_5"><div class="eli-title" id="art_5.tit_1"><p>Prohibited practices</p></div>'
    '<div id="005.001"><p class="oj-normal">1. The following shall be prohibited:</p>'
    + point("(a)", "manipulation;")
    + point("(b)", "scoring, except where: " + point("(i)", "allowed;"))
    + '<p class="oj-normal">Point (b) applies from 2025.</p></div></div>'
)
LONG_RECITAL = (
    '<div id="rct_9"><table><tr><td><p>(9)</p></td><td><p>First sentence on rules. '
    'Second sentence citing Regulation (EU) 2016/679 <a href="#ntr1-X">'
    '(<span class="oj-note-tag">1</span>)</a>. Third sentence ends it.</p></td></tr></table></div>'
    '<p class="oj-note"><a id="ntr1-X">(1)</a> Regulation (EU) 2016/679 (GDPR).</p>'
)


def test_long_paragraph_split_by_points_with_intro_in_each():
    """Each top-level point becomes a piece led by the intro; sub-points and later text stay."""
    units = parse_original(LONG_PARAGRAPH, longer_than(110))

    assert [u["citation"] for u in units] == ["Article 5(1), point (a)", "Article 5(1), point (b)"]
    assert [(u["parent"], u["part"], u["point"]) for u in units] == [
        ("Article 5(1)", "1", "(a)"),
        ("Article 5(1)", "2", "(b)"),
    ]
    assert units[0]["text"] == "1. The following shall be prohibited: (a) manipulation;"
    assert units[1]["text"] == (
        "1. The following shall be prohibited: (b) scoring, except where: (i) allowed; "
        "Point (b) applies from 2025."
    )


def test_consolidated_points_get_their_own_amendment_status():
    """In consolidated text each piece takes the status of the ▼ marker that covers it."""
    body = (
        '<p class="norm">The following shall be prohibited:</p>'
        + grid_point("(a)", "manipulation;")
        + modref("32026R1744: INSERTED")
        + grid_point("(b)", "scraping of faces;")
    )

    units = parse_consolidated(article("5", paragraph("1", body)), longer_than(60))

    assert [u["citation"] for u in units] == ["Article 5(1), point (a)", "Article 5(1), point (b)"]
    assert [u["amendment"] for u in units] == ["", "inserted"]
    assert units[1]["text"] == "1. The following shall be prohibited: (b) scraping of faces;"


def test_long_recital_split_by_sentences_keeps_its_citation():
    """A unit with no points is split between sentences; each piece keeps only its footnotes."""
    units = parse_original(LONG_RECITAL, longer_than(80))

    assert [(u["citation"], u["parent"], u["part"]) for u in units] == [
        ("Recital 9", "Recital 9", "1"),
        ("Recital 9", "Recital 9", "2"),
    ]
    assert (
        units[0]["text"]
        == "First sentence on rules. Second sentence citing Regulation (EU) 2016/679."
    )
    assert units[0]["footnotes"] == "Regulation (EU) 2016/679 (GDPR)."
    assert units[1]["text"] == "Third sentence ends it."
    assert units[1]["footnotes"] == ""


def test_sentence_split_keeps_a_back_reference_with_the_sentence_before():
    """A sentence opening with "Such" or "In that case" is not cut off from the one before."""
    html = (
        '<div id="rct_7"><table><tr><td><p>(7)</p></td><td><p>Rules apply to providers. '
        "Deployers follow instructions. Such deployers keep logs.</p></td></tr></table></div>"
    )

    units = parse_original(html, longer_than(60))

    assert [u["text"] for u in units] == [
        "Rules apply to providers.",
        "Deployers follow instructions. Such deployers keep logs.",
    ]


def test_sentence_split_keeps_the_paragraph_number_with_its_sentence():
    """The "2." that numbers a paragraph is not a sentence end, so it is never a piece alone."""
    html = (
        '<div id="art_4"><div class="eli-title" id="art_4.tit_1"><p>Duties</p></div>'
        '<div id="004.002"><p class="oj-normal">2. Providers comply. Deployers comply.</p></div></div>'
    )

    units = parse_original(html, longer_than(18))

    assert [u["text"] for u in units] == ["2. Providers comply.", "Deployers comply."]


def test_pieces_rebuild_the_exact_text_of_their_unit():
    """Joining a unit's pieces, with the repeated intro taken out, gives back its exact text."""
    for html, too_long in [(LONG_PARAGRAPH, longer_than(110)), (LONG_RECITAL, longer_than(80))]:
        [whole] = parse_original(html)
        pieces = parse_original(html, too_long)
        intro = "1. The following shall be prohibited:" if whole["unit_type"] == "article" else ""
        rest = [piece["text"].removeprefix(intro).strip() for piece in pieces]

        assert len(pieces) == 2
        assert " ".join(filter(None, [intro, *rest])) == whole["text"]
        assert parse_original(html, longer_than(10_000)) == [whole]


def test_left_out_warns_about_unknown_text(caplog):
    """Text of no known kind is counted as "other" and logged, as the layout may have changed."""
    kinds = left_out('<p class="new-layout">Something new</p>')

    assert kinds["other"] == 1
    assert "1 blocks of text are of no known kind" in caplog.text
