from ai_act_copilot.evaluation import first_rank, score_retrieval, summarise


def hit(citation: str, parent: str = "") -> dict[str, str]:
    """Return a minimal search hit."""
    return {"citation": citation, "parent": parent}


def test_first_rank_finds_the_expected_citation():
    """The rank is 1-based and counts the first hit that matches."""
    hits = [hit("Article 50(3)"), hit("Article 5(1)"), hit("Article 5(1)")]

    assert first_rank(hits, ["Article 5(1)"]) == 2


def test_first_rank_counts_a_piece_by_its_parent():
    """A piece whose parent is expected counts, so "Article 5(1)" matches point (f)."""
    hits = [hit("Recital 44"), hit("Article 5(1), point (f)", parent="Article 5(1)")]

    assert first_rank(hits, ["Article 5(1)"]) == 2


def test_first_rank_is_none_when_not_found():
    """No expected citation in the hits gives None."""
    assert first_rank([hit("Article 50(3)")], ["Article 5(1)"]) is None


def test_scores_are_counted_per_half():
    """Each half counts its own questions, top-1, top-5 and found within the depth."""
    answers = {"a": [hit("X")], "b": [hit("Y")] * 6 + [hit("X")], "c": [hit("Y")]}
    questions = [
        {"id": "q1", "half": "tune", "question": "a", "expected": ["X"]},
        {"id": "q2", "half": "tune", "question": "b", "expected": ["X"]},
        {"id": "q3", "half": "check", "question": "c", "expected": ["X"]},
    ]

    results = score_retrieval(questions, lambda question, top_k: answers[question], depth=20)

    assert [r["rank"] for r in results] == [1, 7, None]
    assert summarise(results) == {
        "tune": {"questions": 2, "top 1": 1, "top 5": 1, "within 20": 2},
        "check": {"questions": 1, "top 1": 0, "top 5": 0, "within 20": 0},
    }
