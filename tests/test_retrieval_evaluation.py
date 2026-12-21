from ai_act_copilot.evaluation.retrieval_evaluation import (
    first_rank,
    gate_counts,
    score_gap,
    score_retrieval,
    summarise,
)


def hit(citation: str, parent: str = "", score: float = 0.0) -> dict:
    """Return a minimal search hit."""
    return {"citation": citation, "parent": parent, "score": score}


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


def test_best_is_the_top_hits_score_or_none():
    """Each result keeps the score of its top hit, and None when search finds nothing."""
    answers = {"a": [hit("X", score=2.5), hit("Y", score=1.0)], "b": []}
    questions = [
        {"id": "q1", "half": "tune", "question": "a", "expected": ["X"]},
        {"id": "d1", "half": "tune", "question": "b", "expected": []},
    ]

    results = score_retrieval(questions, lambda question, top_k: answers[question])

    assert [r["best"] for r in results] == [2.5, None]


def test_score_gap_is_lowest_in_scope_against_highest_out_of_scope_per_half():
    """Per half: the worst in-scope best score, the best out-of-scope one and their gap."""
    in_scope = [
        {"half": "tune", "best": 3.0},
        {"half": "tune", "best": 0.5},
        {"half": "check", "best": -2.0},
    ]
    out_of_scope = [
        {"half": "tune", "best": -2.0},
        {"half": "tune", "best": -1.0},
        {"half": "check", "best": 1.0},
    ]

    assert score_gap(in_scope, out_of_scope) == {
        "tune": {"lowest in scope": 0.5, "highest out of scope": -1.0, "gap": 1.5},
        "check": {"lowest in scope": -2.0, "highest out of scope": 1.0, "gap": -3.0},
    }


def test_score_gap_skips_missing_scores_and_leaves_out_the_gap():
    """A result with no hits is ignored; a half missing one side gets no gap."""
    in_scope = [{"half": "tune", "best": 1.0}]
    out_of_scope = [{"half": "tune", "best": None}]

    assert score_gap(in_scope, out_of_scope) == {"tune": {"lowest in scope": 1.0}}


def test_gate_counts_in_scope_declined_and_out_of_scope_let_through():
    """Below the line an in-scope question is a mistake; at or above it an out-of-scope one is."""
    in_scope = [
        {"half": "tune", "best": -7.0},
        {"half": "tune", "best": 2.0},
        {"half": "check", "best": None},
    ]
    out_of_scope = [
        {"half": "tune", "best": -6.0},
        {"half": "tune", "best": -9.0},
        {"half": "check", "best": -5.0},
    ]

    assert gate_counts(in_scope, out_of_scope, line=-6.0) == {
        "tune": {"in scope declined": 1, "out of scope through": 1},
        "check": {"in scope declined": 1, "out of scope through": 1},
    }
