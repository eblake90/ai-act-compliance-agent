from ai_act_copilot.rag.rewrite import (
    annexes_in_roman,
    expand_question,
    nicknames,
    paragraphs_in_brackets,
)

GDPR_NOTE = (
    "Regulation (EU) 2016/679 of the European Parliament and of the Council of 27 April 2016"
    " on the protection of natural persons (General Data Protection Regulation)"
    " (OJ L 119, 4.5.2016, p. 1)."
)


def test_annex_number_in_digits_is_rewritten_in_roman():
    """Annex numbers in digits become Roman; article numbers and annexes above 20 stay as given."""
    assert annexes_in_roman("Which systems are in Annex 3?") == "Which systems are in Annex III?"
    assert annexes_in_roman("annexes 14 and Article 3") == "annexes XIV and Article 3"
    assert annexes_in_roman("Annex 25") == "Annex 25"


def test_paragraph_written_out_becomes_brackets():
    """Both ways of writing out a paragraph become the Act's "Article 6(1)"."""
    assert paragraphs_in_brackets("Does Article 6 paragraph 1 apply?") == "Does Article 6(1) apply?"
    assert paragraphs_in_brackets("Is paragraph 2 of Article 50 met?") == "Is Article 50(2) met?"


def test_nicknames_come_from_footnotes_and_skip_clashing_initials():
    """Short titles and their initials map to the act; initials shared by two acts are dropped."""
    other = GDPR_NOTE.replace("2016/679", "2099/1").replace("General Data", "Great Digital")
    texts = [f"Recital 10: Data\nText.\nFootnotes: {GDPR_NOTE} | {other}"]

    names = nicknames(texts)

    gdpr = "Regulation (EU) 2016/679, General Data Protection Regulation"
    assert names["General Data Protection Regulation"] == gdpr
    assert "GDPR" not in names
    assert nicknames([f"Recital 10: Data\nText.\nFootnotes: {GDPR_NOTE}"])["GDPR"] == gdpr


def test_question_with_a_nickname_gets_the_acts_full_name():
    """Initials match in capitals only; the act's number and title are appended once."""
    names = nicknames([f"Recital 10: Data\nText.\nFootnotes: {GDPR_NOTE}"])

    expanded = expand_question(
        "How does GDPR relate to the general data protection regulation?", names
    )

    assert expanded.endswith("? (Regulation (EU) 2016/679, General Data Protection Regulation)")
    assert expand_question("gdpr", names) == "gdpr"
