from ai_act_copilot.ingestion.load import parse_original


def point(label: str, text: str) -> str:
    """Return the HTML of one labelled point, laid out as a table as in the official text."""
    return (
        f'<table><tbody><tr><td><p class="oj-normal">{label}</p></td>'
        f'<td><p class="oj-normal">{text}</p></td></tr></tbody></table>'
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
