"""Find chunks by their exact words and legal references, and merge ranked lists."""

import re
from collections import defaultdict
from functools import cache

import bm25s
import Stemmer
from chromadb.api.models.Collection import Collection
from llama_index.core.schema import BaseNode, TextNode

from ai_act_copilot.ingestion.index import open_collection

CANDIDATES = 20  # chunks each search hands to the fusion step, and fusion to the re-ranker
RRF_K = 60  # the usual constant in reciprocal rank fusion; it is not tuned here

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
ANNEX_IN_DIGITS = re.compile(r"\b(annex(?:es)?) (\d{1,2})\b", re.IGNORECASE)
PARAGRAPH_AFTER = re.compile(r"\b(article \d+[a-z]?),? paragraph (\d+[a-z]?)\b", re.IGNORECASE)
PARAGRAPH_BEFORE = re.compile(r"\bparagraph (\d+[a-z]?) of (article \d+[a-z]?)\b", re.IGNORECASE)
# The Act numbers its annexes in Roman numerals; people often write "Annex 3" for Annex III.
ROMANS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X")
ROMANS += tuple("X" + numeral for numeral in ROMANS)  # XI to XX
POINT = re.compile(r"\bpoints? (?:\(([a-z0-9]+)\)|(\d+)\b)")
ACT_NUMBER = re.compile(r"\b(\d{1,4}/\d{1,4})\b")
# A footnote that names another act starts with it ("Regulation (EU) 2016/679 of ...") and
# may give its short title in brackets just before the Official Journal reference.
FOOTNOTE_ACT = re.compile(
    r"(?:Regulation|Directive|Decision)(?: \([A-Za-z, ]+\))?(?: No)? (\d+/\d+)\S*"
)
SHORT_TITLE = re.compile(r"\(([A-Z][^()]*)\) \(OJ")
OWN_ACT = "2024/1689"  # the AI Act itself, which needs no nickname
FOOTNOTES = "\nFootnotes: "  # what separates a chunk's text from its footnotes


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


def roman(number: str) -> str:
    """Write an annex number given in digits as the Roman numeral the Act uses.

    Input: an annex number, such as "3" or "III".
    Output: "III" for "3"; a number already in Roman numerals, or above 20, is returned as is.
    Why: the Act numbers annexes I to XIV, but a question may say "Annex 3".
    """
    if number.isdigit() and 0 < int(number) <= len(ROMANS):
        return ROMANS[int(number) - 1]
    return number


def annexes_in_roman(question: str) -> str:
    """Rewrite annex numbers a question gives in digits as the Act's Roman numerals.

    Input: the question, such as "Which systems are listed in Annex 3?".
    Output: the same question with "Annex III"; anything else is left as it was.
    Why: the meaning search and the re-ranker read the question as written, and "3" pulls
    them toward every "point 3" and "(3)"; written "Annex III", it matches the Act's text.
    """
    return ANNEX_IN_DIGITS.sub(lambda match: f"{match[1]} {roman(match[2])}", question)


def paragraphs_in_brackets(question: str) -> str:
    """Rewrite "Article 6 paragraph 1" and "paragraph 1 of Article 6" as "Article 6(1)".

    Input: the question.
    Output: the same question with each such paragraph reference in the Act's own form.
    Why: the Act cites paragraphs as "Article 6(1)", so that is the form both searches and
    the re-ranker can match; only questions are rewritten, never the Act's text.
    """
    question = PARAGRAPH_AFTER.sub(r"\1(\2)", question)
    return PARAGRAPH_BEFORE.sub(r"\2(\1)", question)


def nicknames(texts: list[str]) -> dict[str, str]:
    """Find the short names of other acts the AI Act cites, from its own footnotes.

    Input: stored chunk texts; footnotes follow "\nFootnotes: ", separated by " | ".
    Output: nickname -> the act it stands for, such as "GDPR" -> "Regulation (EU) 2016/679,
    General Data Protection Regulation". Both the short title and its initials (3 or more
    capitals) are nicknames; a nickname that would point to two acts is left out.
    Why: people say "GDPR", the Act says "Regulation (EU) 2016/679"; reading the names from
    the footnotes means no hand-kept list to go stale.
    """
    acts = defaultdict(set)
    for text in texts:
        for note in text.partition(FOOTNOTES)[2].split(" | "):
            act, title = FOOTNOTE_ACT.match(note), SHORT_TITLE.search(note)
            if act and title and act[1] != OWN_ACT:
                label = f"{act[0]}, {title[1]}"
                initials = "".join(word[0] for word in title[1].split() if word[0].isupper())
                acts[title[1]].add(label)
                if len(initials) >= 3:
                    acts[initials].add(label)
    return {name: labels.pop() for name, labels in acts.items() if len(labels) == 1}


def expand_question(question: str, names: dict[str, str]) -> str:
    """Add the full name of any act the question calls by a nickname.

    Input: the question and the table from nicknames().
    Output: the question, followed by "(Regulation (EU) 2016/679, General Data Protection
    Regulation)" style text for each act it names; unchanged if it names none.
    Why: both searches then see the words the Act itself uses. Initials must match in
    capitals ("DSA"), titles in any case, and only as whole words.
    """
    labels = []
    for name, label in names.items():
        flags = 0 if name.isupper() else re.IGNORECASE
        if label not in labels and re.search(rf"\b{re.escape(name)}\b", question, flags):
            labels.append(label)
    return question + "".join(f" ({label})" for label in labels)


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


def keyword_search(question: str, keywords: dict, wanted: dict[str, str]) -> list[BaseNode]:
    """Find the chunks that share the most telling words with a question.

    Input: the question, a keyword index and the metadata filters in force (key -> value).
    Output: up to CANDIDATES nodes, best BM25 score first; chunks that share no word with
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
        if scores[position] <= 0 or len(found) == CANDIDATES:
            break
        if all(node.metadata[key] == value for key, value in wanted.items()):
            found.append(node)
    return found


def fuse(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Combine ranked lists of chunk ids by reciprocal rank fusion.

    Input: lists of ids, best first, and the fusion constant k.
    Output: (id, score) pairs, best first, where score is the sum of 1 / (k + rank) over the
    lists the id appears in.
    Why: meaning and keyword scores are on different scales; ranks are not, so fusing on
    rank needs no weights to tune.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, 1):
            scores[id_] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
