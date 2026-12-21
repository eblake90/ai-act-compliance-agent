from ai_act_copilot.rag.citations import (
    check_against_act,
    check_citations,
    check_quotes,
    cited_labels,
    cited_source,
    named_units,
    paste_quotes,
    tag,
    texts_in,
)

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


def test_a_missing_comma_before_point_still_matches_the_source():
    sources = [
        {"citation": "Annex III, point 4", "version": "consolidated", "text": "(a) recruitment"}
    ]

    assert cited_source("Annex III point 4(a), consolidated", sources) == 0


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


ACT = {  # (citation, version) -> the unit lookup would return
    ("Article 6(2)", "consolidated"): {"citation": "Article 6(2)", "text": "2. ... Annex III ..."},
    ("Article 6(2)", "original"): {"citation": "Article 6(2)", "text": "2. ... Annex III ..."},
    ("Article 6(1a)", "consolidated"): {"citation": "Article 6(1a)", "text": "1a. ..."},
    ("Article 6, point (9)", "consolidated"): {"citation": "Article 6", "text": "... (9) ..."},
    ("Annex III, point 4(a)", "consolidated"): {
        "citation": "Annex III, point 4",
        "text": "4. Employment: (a) recruitment; (b) promotion.",
    },
    ("Article 5(1)(c)", "consolidated"): {
        "citation": "Article 5(1), point (c)",
        "text": "(c) the evaluation or classification of natural persons ...",
    },
    ("Article 16, point (a)", "consolidated"): {
        "citation": "Article 16, point (a)",
        "text": "(a) ensure that their high-risk AI systems are compliant;",
    },
    ("Annex III, point 4(c)", "consolidated"): {
        "citation": "Annex III, point 4",
        "text": "4. Employment: (a) recruitment; (b) promotion.",
    },
    ("Article 5(1)(h)(i)", "consolidated"): {
        "citation": "Article 5(1), point (h)",
        "text": "(h) remote biometric identification, unless: (i) a search; (ii) a threat;",
    },
    ("Article 5(1)(h)(iv)", "consolidated"): {
        "citation": "Article 5(1), point (h)",
        "text": "(h) remote biometric identification, unless: (i) a search; (ii) a threat;",
    },
    ("Article 113, point (c)", "consolidated"): {
        "citation": "Article 113, point (c)",
        "text": "(c) Chapter III shall apply from: (i) 2 December 2027; (ii) 2 August 2028;",
    },
    ("Article 113, point (c)", "original"): {
        "citation": "Article 113, point (c)",
        "text": "(c) Article 6(1) shall apply from 2 August 2027.",
    },
}


def find(citation, version):
    return ACT.get((citation, version))


def test_named_units_lists_every_article_annex_and_recital_in_a_result():
    result = {
        "citation": "Article 6",
        "results": [{"citation": "Article 5(1), point (c)"}, {"citation": "Recital 31"}],
        "provisions": [{"citation": "Annex III", "text": "see Article 49"}],
        "note": "",
    }

    assert named_units(result) == {"Article 6", "Article 5", "Recital 31", "Annex III"}
    assert named_units("not a result") == set()


def test_part_of_a_shown_article_is_kept_when_the_act_has_it():
    reply = "High-risk [Article 6(2), consolidated] under [Annex III, point 4(a), consolidated]."

    text, cited, dropped = check_against_act(reply, {"Article 6", "Annex III"}, find)

    assert text == reply and dropped == []
    assert [unit["citation"] for unit in cited] == ["Article 6(2)", "Annex III, point 4"]


def test_citation_is_removed_when_not_shown_missing_or_in_the_wrong_version():
    reply = (
        "A [Article 6(2), consolidated] B [Article 26(1), consolidated] "
        "C [Article 6(9), consolidated] D [Article 6(1a), original] "
        "E [Annex III, point 4(c), consolidated] F [Article 6(1)–(3), consolidated]."
    )

    text, _, dropped = check_against_act(reply, {"Article 6", "Annex III"}, find)

    assert text == "A [Article 6(2), consolidated] B C D E F."
    assert dropped == [
        "Article 26(1), consolidated",  # its article was never shown by a tool
        "Article 6(9), consolidated",  # the Act has no such paragraph
        "Article 6(1a), original",  # inserted later: not in the original
        "Annex III, point 4(c), consolidated",  # point 4 has no (c)
        "Article 6(1)–(3), consolidated",  # a range, not one provision
    ]


def test_citation_naming_both_versions_needs_both():
    reply = "[Article 6(2), original, consolidated] [Article 6(1a), original, consolidated]"

    text, cited, dropped = check_against_act(reply, {"Article 6"}, find)

    assert text == "[Article 6(2), original, consolidated]"
    assert cited[0]["version"] == "original, consolidated"
    assert dropped == ["Article 6(1a), original, consolidated"]


def test_points_written_in_short_form_are_kept_when_the_act_has_them():
    reply = (
        "Banned [Article 5(1)(c), consolidated]. Providers must [Article 16(a), consolidated] "
        "but not [Article 16(m), consolidated]."
    )

    text, cited, dropped = check_against_act(reply, {"Article 5", "Article 16"}, find)

    assert text == (
        "Banned [Article 5(1)(c), consolidated]. Providers must [Article 16(a), consolidated] "
        "but not."
    )
    assert [unit["citation"] for unit in cited] == [
        "Article 5(1), point (c)",
        "Article 16, point (a)",
    ]
    assert dropped == ["Article 16(m), consolidated"]


def test_a_missing_paragraph_is_not_saved_by_the_whole_article_it_falls_back_to():
    _, _, dropped = check_against_act("[Article 6(9), consolidated]", {"Article 6"}, find)

    assert dropped == ["Article 6(9), consolidated"]


def test_a_point_cited_without_the_comma_before_it_is_kept_when_the_act_has_it():
    reply = "High-risk [Annex III point 4(a), consolidated] but not [Annex III point 4(z), consolidated]."

    text, cited, dropped = check_against_act(reply, {"Annex III"}, find)

    assert text == "High-risk [Annex III point 4(a), consolidated] but not."
    assert [unit["citation"] for unit in cited] == ["Annex III, point 4"]
    assert dropped == ["Annex III point 4(z), consolidated"]


def test_a_sub_point_below_a_stored_point_is_kept_when_the_point_has_it():
    reply = (
        "Allowed [Article 5(1)(h)(i), consolidated] but not [Article 5(1)(h)(iv), consolidated]."
    )

    text, cited, dropped = check_against_act(reply, {"Article 5"}, find)

    assert text == "Allowed [Article 5(1)(h)(i), consolidated] but not."
    assert [unit["citation"] for unit in cited] == ["Article 5(1), point (h)"]
    assert dropped == ["Article 5(1)(h)(iv), consolidated"]


def test_a_sub_point_the_index_has_no_row_for_is_kept_when_its_point_has_it():
    reply = (
        "From [Article 113, point (c)(i), consolidated] and [Article 113(c)(ii), consolidated],"
        " not [Article 113, point (c)(i), original], [Article 113, point (c)(i), original,"
        " consolidated] or [Article 113, point (c)(iii), consolidated]."
    )

    text, cited, dropped = check_against_act(reply, {"Article 113"}, find)

    assert text == (
        "From [Article 113, point (c)(i), consolidated] and [Article 113(c)(ii), consolidated],"
        " not, or."
    )
    assert [unit["citation"] for unit in cited] == ["Article 113, point (c)"]
    assert dropped == [
        "Article 113, point (c)(i), original",
        "Article 113, point (c)(i), original, consolidated",
        "Article 113, point (c)(iii), consolidated",
    ]


def test_a_quote_is_kept_with_the_acts_own_citation_and_pasted_word_for_word():
    reply = "Here it is:\n{{Article 5(1)(c), consolidated}}\nIt bans social scoring."
    text, cited, dropped = check_against_act(reply, {"Article 5"}, find)

    assert text == "Here it is:\n{{Article 5(1), point (c), consolidated}}\nIt bans social scoring."
    assert dropped == []
    assert paste_quotes(text, cited) == (
        "Here it is:\n(c) the evaluation or classification of natural persons ...\n"
        "It bans social scoring."
    )


def test_a_quote_not_shown_missing_or_in_two_versions_is_removed():
    reply = (
        "{{Article 6(1a), consolidated}} {{Article 6(9), consolidated}} "
        "{{Article 113, point (c), original, consolidated}}"
    )
    text, cited, dropped = check_against_act(reply, {"Article 6", "Article 113"}, find)

    assert (text, cited) == (
        "{{Article 6(1a), consolidated}}",
        [ACT[("Article 6(1a)", "consolidated")] | {"version": "consolidated"}],
    )
    assert dropped == [
        "Article 6(9), consolidated",
        "Article 113, point (c), original, consolidated",
    ]


def test_paste_quotes_sets_out_each_quote_in_the_frame_given():
    source = {"citation": "Article 6(1a)", "version": "consolidated", "text": "1a. ..."}

    pasted = paste_quotes("{{Article 6(1a), consolidated}}", [source], "<{citation}>{text}")

    assert pasted == "<Article 6(1a), consolidated>1a. ..."


DEROGATION = (
    "It does not pose a significant risk of harm, including by not materially influencing the"
    " outcome\xa0of decision making. The use of ‘real-time’ systems is a narrow procedural task."
)


def test_an_inexact_quote_loses_its_marks_and_keeps_its_words():
    reply = 'It "does not materially influence the outcome of decision making" [Article 6(3)].'

    text, unquoted = check_quotes(reply, [DEROGATION])

    assert text == "It does not materially influence the outcome of decision making [Article 6(3)]."
    assert unquoted == ["does not materially influence the outcome of decision making"]


def test_an_exact_quote_keeps_its_marks():
    for quote in (
        '"by not materially influencing the outcome of decision making"',
        "“By not materially influencing the outcome of decision making.”",
        "\"The use of 'real-time' systems\"",
        '"a significant risk of harm ... a narrow procedural task"',
        '"does not pose a **significant risk** of harm"',
    ):
        assert check_quotes(f"It says {quote}.", [DEROGATION]) == (f"It says {quote}.", [])


def test_a_quote_must_match_whole_words_in_one_text():
    for quote in ("narrow procedural tasks", "row procedural task", "risk of harm made up"):
        assert check_quotes(f'"{quote}"', [DEROGATION, "made up"]) == (quote, [quote])


def test_short_quotes_and_pasted_provisions_are_left_alone():
    reply = 'A "minimal risk" system.\n"{{Article 6(3), consolidated}} as it stands today"'

    assert check_quotes(reply, []) == (reply, [])


def test_texts_in_lists_every_text_of_a_result_at_any_depth():
    assert texts_in({"a": "one", "b": [{"c": "two"}, 3, None]}) == ["one", "two"]
