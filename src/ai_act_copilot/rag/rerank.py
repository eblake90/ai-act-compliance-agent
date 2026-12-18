"""Put search candidates in order with a cross-encoder that reads each next to the question."""

from collections.abc import Callable
from functools import cache

from fastembed.rerank.cross_encoder import TextCrossEncoder

from ai_act_copilot.config import MODEL_DIR, RERANK_MODEL

Reranker = Callable[[str, list[str]], list[float]]  # (question, passages) -> one score each


@cache
def default_reranker() -> Reranker:
    """Load the re-ranking model named in config once per process.

    Input: none; the model is cached in data/models like the embedding model.
    Output: a function that scores (question, passages), one score per passage.
    Why: a cross-encoder reads the question and a passage together, so it judges whether the
    passage answers the question better than either search, which compare them apart.
    """
    model = TextCrossEncoder(RERANK_MODEL, cache_dir=str(MODEL_DIR))
    return lambda question, passages: [float(score) for score in model.rerank(question, passages)]


def rerank(
    question: str, candidates: list[dict], passages: list[str], reranker: Reranker | None = None
) -> list[dict]:
    """Score each candidate hit against the question and sort the hits by that score.

    Input: the question; the candidate hits; the text the model reads for each hit, in the
    same order; and the scoring function (the model from config if None).
    Output: the hits, best first, each with "score" set to the model's raw score (a logit:
    higher is better, it can be negative).
    Why: the searches compare the question and a chunk apart; reading them together orders
    the candidates better, which is what decides the top few.
    """
    scores = (reranker or default_reranker())(question, passages)
    scored = [hit | {"score": score} for hit, score in zip(candidates, scores, strict=True)]
    return sorted(scored, key=lambda hit: hit["score"], reverse=True)
