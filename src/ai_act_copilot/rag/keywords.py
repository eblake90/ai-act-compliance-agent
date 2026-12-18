"""Find chunks by their exact words and legal references."""

import re
from functools import cache

import bm25s
import Stemmer
from chromadb.api.models.Collection import Collection
from llama_index.core.schema import BaseNode, TextNode

from ai_act_copilot.ingestion.index import open_collection
from ai_act_copilot.rag.rewrite import nicknames, roman

STEMMER = Stemmer.Stemmer("english")
STOPWORDS = frozenset(bm25s.stopwords.STOPWORDS_EN)
WORD = re.compile(r"[a-z0-9]+")
DASHES = re.compile(r"[\u2010-\u2015\u2212]")
QUOTES = str.maketrans("\u2018\u2019\u201c\u201d", "''\"\"")
# "Article 6(1)", or a list after the plural: "Articles 9, 10(2) and 15"; each number is then read
# by ARTICLE_NUMBER. Ranges ("Articles 8 to 15") keep only their first number.
ARTICLE = re.compile(
    r"\barticle (\d+[a-z]?(?:\(\d+[a-z]?\))?)"
    r"|\barticles (\d+[a-z]?(?:\(\d+[a-z]?\))?(?:(?:, | and | or )\d+[a-z]?(?:\(\d+[a-z]?\))?)*)"
)
ARTICLE_NUMBER = re.compile(r"(\d+[a-z]?)(\(\d+[a-z]?\))?")
ANNEX = re.compile(r"\bannex(?:es)? (\d{1,2}|[ivx]+)\b")
POINT = re.compile(r"\bpoints? (?:\(([a-z0-9]+)\)|(\d+)\b)")
ACT_NUMBER = re.compile(r"\b(\d{1,4}/\d{1,4})\b")


def tokenize(text: str) -> list[str]:
    """Split text into the words keyword search compares, plus tokens for legal references.

    Input: a chunk's text or a question.
    Output: stemmed words without stopwords, then tokens such as "art:6", "art:6(1)",
    "annex:iii", "point:f" and "act:2016/679" for each reference found.
    Why: one function for both sides makes them match; reference tokens keep "Article 6" and
    "point (a)" findable, where the plain words would be lost as numbers or stopwords.
    """
    text = DASHES.sub("-", text.lower().translate(QUOTES)).replace("iz", "is")
    words = STEMMER.stemWords([w for w in WORD.findall(text) if w not in STOPWORDS])
    references = []
    for match in ARTICLE.finditer(text):
        for number, paragraph in ARTICLE_NUMBER.findall(match[1] or match[2]):
            references.append(f"art:{number}")
            if paragraph:
                references.append(f"art:{number}{paragraph}")
    references += [f"annex:{roman(match[1]).lower()}" for match in ANNEX.finditer(text)]
    references += [f"point:{match[1] or match[2]}" for match in POINT.finditer(text)]
    references += [f"act:{match[1]}" for match in ACT_NUMBER.finditer(text)]
    return words + references


def keyword_index(collection: Collection) -> dict:
    """Build the keyword index over every chunk in a collection.

    Input: the ChromaDB collection that holds the chunks.
    Output: a dict with the BM25 index ("bm25"), the chunks as nodes in the same order
    ("nodes") and the nickname table ("nicknames").
    Why: keyword search runs in memory next to the vector store, from the same stored text,
    so the two searches always cover the same chunks.
    """
    stored = collection.get(include=["documents", "metadatas"])
    texts = stored["documents"]
    bm25 = bm25s.BM25()
    bm25.index([tokenize(text) for text in texts], show_progress=False)
    nodes = [
        TextNode(id_=id_, text=text, metadata=metadata)
        for id_, text, metadata in zip(stored["ids"], texts, stored["metadatas"], strict=True)
    ]
    return {"bm25": bm25, "nodes": nodes, "nicknames": nicknames(texts)}


@cache
def default_keyword_index() -> dict:
    """Build the keyword index over the collection on disk once per process.

    Input: none.
    Output: the keyword index from keyword_index().
    Why: building it takes about a second, too slow to repeat for every question.
    """
    return keyword_index(open_collection())


def keyword_search(question: str, keywords: dict, wanted: dict[str, str], k: int) -> list[BaseNode]:
    """Find the chunks that share the most telling words with a question.

    Input: the question, a keyword index, the metadata filters in force (key -> value) and
    how many nodes to return.
    Output: up to k nodes, best BM25 score first; chunks that share no word with
    the question, or fail a filter, are left out.
    Why: catches exact terms (names, references, rare words) that meaning search can rank
    low; all chunks are scored first and filtered after, as BM25 has no filters of its own.
    """
    query = tokenize(question)
    if not query:
        return []
    scores = keywords["bm25"].get_scores(query)
    found = []
    for position in scores.argsort()[::-1]:
        node = keywords["nodes"][position]
        if scores[position] <= 0 or len(found) == k:
            break
        if all(node.metadata[key] == value for key, value in wanted.items()):
            found.append(node)
    return found
