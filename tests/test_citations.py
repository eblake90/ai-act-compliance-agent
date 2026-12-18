from ai_act_copilot.rag.citations import check_citations, cited_labels, cited_source, tag

BAN = {
    "citation": "Article 5(1)",
    "version": "consolidated",
    "text": "1. The following AI practices shall be prohibited: (a) scoring; (f) emotions.",
}
DEFINITION = {
    "citation": "Article 3, point (39)",
    "version": "original, consolidated",
    "text": "(39) 'emotion recognition system' means an AI system ...",
}


def test_tag_is_citation_then_version_in_brackets():
    """The tag is the hit's citation and version, as stored, in square brackets."""
    assert tag(BAN) == "[Article 5(1), consolidated]"
    assert tag(DEFINITION) == "[Article 3, point (39), original, consolidated]"


def test_citation_matches_its_source_in_any_version_it_has():
    """A citation may name one or all of the source's versions, but no other."""
    sources = [BAN, DEFINITION]

    assert cited_source("Article 3, point (39), original", sources) == 1
    assert cited_source("Article 3, point (39), original, consolidated", sources) == 1
    assert cited_source("Article 5(1), original", sources) is None
    assert cited_source("Article 5(1)", sources) is None


def test_point_label_is_kept_only_if_the_point_is_in_the_text():
    """ "point (f)" may be added to a source that has (f); a point it lacks is invented."""
    assert cited_source("Article 5(1), point (f), consolidated", [BAN]) == 0
    assert cited_source("Article 5(1), point (h), consolidated", [BAN]) is None
    assert cited_source("Article 5(1), paragraph 2, consolidated", [BAN]) is None


def test_several_points_count_only_if_each_named_point_is_in_the_text():
    """A range or list of points is kept when every label it names is in the source's text."""
    assert cited_source("Article 5(1), points (a)–(f), consolidated", [BAN]) == 0
    assert cited_source("Article 5(1), points (a) and (f), consolidated", [BAN]) == 0
    assert cited_source("Article 5(1), points (a), (f), consolidated", [BAN]) == 0
    assert cited_source("Article 5(1), points (a)–(h), consolidated", [BAN]) is None


def test_point_labels_glued_to_the_citation_follow_the_same_rule():
    """ "Article 5(1)(f)" and "point 3(b)" count like "point (f)", only if the point exists."""
    education = {
        "citation": "Annex III, point 3",
        "version": "original, consolidated",
        "text": "3. Education: (a) admission; (b) evaluating learning outcomes.",
    }

    assert cited_source("Article 5(1)(f), consolidated", [BAN]) == 0
    assert cited_source("Annex III, point 3(b), original", [education]) == 0
    assert cited_source("Article 5(1)(h), consolidated", [BAN]) is None
    assert cited_source("Annex III, point 3(b)(x), original", [education]) is None


def test_invented_citation_is_removed_and_listed():
    """A citation with no source is cut from the reply; the sources cited come back in order."""
    reply = "Banned [Article 5(1), point (f), consolidated]. Fined [Article 99(3), consolidated]."

    text, cited, dropped = check_citations(reply, [DEFINITION, BAN])

    assert text == "Banned [Article 5(1), point (f), consolidated]. Fined."
    assert cited == [BAN]
    assert dropped == ["Article 99(3), consolidated"]


def test_cited_labels_lists_each_sources_citations_as_written_without_versions():
    """Each source gets the citations the reply gives it, once each, versions left off."""
    reply = (
        "Banned [Article 5(1), point (f), consolidated]. Also [Article 5(1)(a), consolidated]."
        " Again [Article 5(1), point (f), consolidated]. Defined [Article 3, point (39), original]."
    )

    assert cited_labels(reply, [BAN, DEFINITION]) == [
        ["Article 5(1), point (f)", "Article 5(1)(a)"],
        ["Article 3, point (39)"],
    ]
