from ai_act_copilot.rag.rerank import rerank


def test_hits_are_sorted_by_the_scorer_and_carry_its_score():
    """The scorer gets the question and the passages; hits come back best first."""
    seen = {}

    def scorer(question: str, passages: list[str]) -> list[float]:
        seen.update(question=question, passages=passages)
        return [-0.5, 3.0, 1.0]

    candidates = [{"citation": c, "score": 0.01} for c in ("Article 5", "Annex III", "Recital 12")]
    hits = rerank("Is it allowed?", candidates, ["five", "three", "twelve"], scorer)

    assert [(h["citation"], h["score"]) for h in hits] == [
        ("Annex III", 3.0),
        ("Recital 12", 1.0),
        ("Article 5", -0.5),
    ]
    assert seen == {"question": "Is it allowed?", "passages": ["five", "three", "twelve"]}
