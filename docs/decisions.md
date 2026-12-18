# Design decisions

## Ingestion and chunking

### Sources

Two versions of Regulation (EU) 2024/1689 are indexed side by side:

| Version | CELEX | What it is |
| --- | --- | --- |
| `original` | 32024R1689 | The text as published in the Official Journal on 12 July 2024. It is the authentic text and the only one with recitals. |
| `consolidated` | 02024R1689-20260727 | The text as amended by Regulation (EU) 2026/1744, consolidated on 27 July 2026. It shows the wording in force but is a documentation tool with no legal effect. |

EUR-Lex answers scripts with a bot check, so both files are downloaded from the Publications Office Cellar service, which serves the same official documents. Each chunk's `source_url` still points to the EUR-Lex page a reader would open.

The pipeline has three stages. The downloaded XHTML is kept unchanged in `data/raw/`. The parser turns it into a list of units in memory. The units are embedded and stored in ChromaDB in `data/index/`.

### One chunk per legal unit

A chunk is one unit of the Act's own structure, not a fixed number of characters:

| Part of the Act | One chunk is | Example citation |
| --- | --- | --- |
| Recitals | one recital | `Recital 27` |
| Article with numbered paragraphs | one paragraph, with its points | `Article 6(1)` |
| Article without numbered paragraphs | one top-level point | `Article 3, point (1)` |
| Short article with neither | the whole article | `Article 4` (original text) |
| Annex | one point, under its section | `Annex VIII, Section A, point 1` |
| Title, legal basis and status | one document information chunk per version | `Regulation (EU) 2024/1689` |

Why this rule:

- **Citations are exact.** Legal answers cite paragraphs. A chunk that is a paragraph gives the citation directly and never mixes two provisions.
- **No overlap is needed.** Overlap repairs sentences that a fixed-size splitter cuts in half. Splitting on the legislator's own boundaries cuts nothing.
- **Chunks are small.** The median chunk is 56 words, so a handful of retrieved chunks fits easily in a prompt.

Details that keep the rule honest:

- Only direct children of an article count as its paragraphs. Articles 102 to 110 amend other laws and quote their new paragraphs; the quoted text stays inside the article that quotes it.
- Text before the first paragraph or point, such as an annex's opening sentence, becomes its own chunk cited as the whole article or annex.
- Lettered points such as (a) and (b) stay inside the numbered paragraph or point above them, unless that unit is too long to embed (see below). Where an annex's top-level points are lettered, as in Annex XIII, each lettered point is its own chunk.

### Units longer than the embedding window

The embedding model reads 512 tokens. A unit whose heading and text do not fit, with a small margin, would be embedded from its start only, so it is split into pieces and every word of the Act stays searchable:

- A paragraph or annex point with lettered points becomes one piece per top-level point. Each piece starts with the paragraph's introductory sentence and is cited as the point: `Article 5(1), point (f)`, `Annex IV, point 2(a)`.
- A unit without points, such as a long recital, is split between sentences into the fewest pieces that fit. A piece does not start with a sentence that points back to the one before, such as one opening with "Such" or "In that case". The pieces keep the unit's citation, and their heading shows the part: `Recital 9 (part 2)`.
- Every piece records `parent`, the citation of the whole unit, and `part`, its position. All pieces of `Article 5(1)` can be fetched by `parent` and read in order, so a search can match one point while the answer rests on the whole paragraph.

Length is measured with the model's own tokenizer. The split never changes the wording: a unit is split only if its pieces, joined without the repeated introductory sentence, give back its exact text. 35 units are split, 17 by points and 18 by sentences, into 196 pieces.

The effect was measured on the consolidated text. Questions answered by points (e) to (h) of Article 5(1), the list of prohibited practices, ranked that paragraph between 9th and beyond 100th before the split. After it, the matching point ranks between 1st and 4th.

### What a chunk holds

The embedded text starts with a heading, so that a search for a topic also matches titles:

```
Article 6(1): Classification rules for high-risk AI systems
Chapter III: High-risk AI systems, Section 1: Classification of AI systems as high-risk
1. Irrespective of whether an AI system is placed on the market or put into service ...
```

Annex chunks carry the annex title together with the section and numbered heading they sit under.

If a unit cites footnotes, their text follows on a last line labelled `Footnotes:`. The unit's own text stays the Act's wording. The official text footnotes another act where it is first cited, and that footnote is where the act's full title and common name appear.

The document information chunk holds the lines that describe the Act as a whole, in the source's own words: the title and date, the legal basis ("Having regard to ..."), the closing lines, and for the consolidated version the disclaimer and the amending act.

Every chunk stores this metadata: `version`, `unit_type`, `number`, `paragraph`, `point`, `title`, `chapter`, `chapter_title`, `section`, `section_title`, `citation`, `source_url`, `amendment`, `parent`, `part`. It supports exact lookups (all chunks of Article 6) and filters (only the consolidated text) without a vector search. The metadata is stored but not embedded.

### Amendment status

In the consolidated text the publisher marks what Regulation (EU) 2026/1744 changed. Each consolidated article and annex chunk records one of:

| `amendment` | Meaning | Chunks |
| --- | --- | --- |
| `inserted` | the whole unit is new | 70 |
| `replaced` | the whole unit was rewritten | 37 |
| `amended` | part of the unit changed, for example one added point | 11 |
| empty | wording unchanged since 2024 | 772 |

A piece of a split paragraph has its own status, so an inserted point is marked `inserted` even when the rest of its paragraph is unchanged. This lets an answer say that a provision was changed in 2026, and lets the same citation be compared across the two versions.

### Embedding and storage

- Embeddings are computed locally with `BAAI/bge-small-en-v1.5` (384 dimensions) through FastEmbed. No text leaves the machine during ingestion. The model is downloaded once to `data/models/`.
- Both versions live in one ChromaDB collection, `ai_act`. The chunk id is `version:citation`, for example `consolidated:Article 6(1)`. A piece of a split unit is `version:parent, part N`, for example `consolidated:Article 5(1), part 8`.
- A rebuild deletes a version's chunks before adding them again, because ChromaDB keeps the old text when an existing id is added. Two units with the same id stop ingestion with an error before anything is written.

### Numbers from the current build

| | Original | Consolidated |
| --- | --- | --- |
| Recital chunks | 195 (180 recitals) | 0 |
| Article chunks | 685 (113 articles) | 751 (119 articles) |
| Annex chunks | 136 (13 annexes) | 139 (14 annexes) |
| Document information | 1 | 1 |
| Total | 1,017 | 891 |

The index holds 1,908 chunks. Running `ai-act ingest` again gives the same 1,908.

### What is left out

Almost nothing. Footnotes travel with the unit that cites them, and the lines about the Act as a whole are kept in the document information chunk. What stays outside the index is page headers and footers, the fixed preamble formulas such as "Whereas:", the signatures, and in the consolidated version the amendment table's column headings and the amendment markers. None of it contains obligations. `ai-act ingest` prints the count of each kind on every run and logs a warning if it meets text of a kind it does not know, which is the signal that the page layout has changed.

Counted in words and before any split, the recitals, articles and annexes, the chapter and section headings carried on each article, the footnotes, the document information chunk and the left-out text add up to the whole body of each file: 90,002 words for the original, of which 47 are left out, and 60,870 for the consolidated text, of which 14 are left out.

### Known limits

- **Long footnote lines.** The Act's text is always embedded in full. In 9 chunks the footnotes line that follows it runs past the model's 512 tokens, so part of those footnotes is stored and returned but not embedded.
- **Sentence pieces.** A unit without points is split between sentences, and a cut can separate two sentences that explain each other. The `parent` link restores the whole unit for reading; the search works on the piece.
- **Names of other acts.** An act's common name appears only in the footnote at its first citation. Regulation (EU) 2016/679 is cited in 39 chunks and named "General Data Protection Regulation" in one, so a search by common name can miss the others. Mapping common names to act numbers belongs to the retrieval step.
- **Document information chunk.** It mixes several kinds of lines, so vector search rarely ranks it first for a question such as the Act's legal basis. It is meant to be fetched directly, by its id or by `unit_type`.
- **Deleted provisions.** A provision that the amending regulation deleted has no consolidated chunk and is not flagged. There are four: Article 10(5), Annex I Section A point 1, and Annex VIII Section B points 7 and 9. Flagging them needs a comparison of the two versions that allows for renumbering, as when Article 4 became Article 4(1) to (3).
- **Layout dependence.** The parser relies on the element ids and classes of the current Cellar XHTML. A new consolidated version should be checked against the "left out" report and the chunk counts before it is trusted.
- **Index size.** ChromaDB does not reclaim disk space from replaced chunks, so `data/index/` grows with each rebuild. Deleting the folder and running `ai-act ingest` gives a clean index.

## Retrieval and answers

### How a question is answered

1. **Rewrite references.** Annex numbers in digits become the Act's Roman numerals ("Annex 3" to "Annex III"), and "Article 6 paragraph 1" becomes "Article 6(1)". Another act's common name gets its full reference added: "GDPR" adds "Regulation (EU) 2016/679, General Data Protection Regulation". The names are read from the Act's own footnotes when the keyword index is built, so there is no hand-kept list.
2. **Search twice.** Meaning search compares the question's embedding with the stored chunks. Keyword search (BM25 on stemmed words) finds exact terms, and also matches references such as `Article 6(2)`, `Annex III`, `point (f)` and `2016/679` as single tokens. Each returns its best 20.
3. **Merge.** The two lists are merged by reciprocal rank fusion (k = 60, not tuned). A chunk worded the same in both versions becomes one hit that names both.
4. **Re-rank.** A local cross-encoder (`Xenova/ms-marco-MiniLM-L-6-v2`) reads the question with each of the best 20 and puts them in order. The best 5 are kept. Its score is the hit's score.
5. **Decline check.** If the best score is below -6, the fixed decline is returned and the chat model is not called.
6. **Whole units.** A hit that is a piece of a split unit is replaced by the whole unit, keeping the piece that matched (see [Units longer than the embedding window](#units-longer-than-the-embedding-window)). The best sources are kept up to 2,500 words; the first is always kept.
7. **Answer.** The chat model gets each source's tag, title, amendment status and text, and must cite a tag after every claim. It may not quote; it writes in its own words, and any quotation marks left in the reply are removed.
8. **Check citations.** A tag that matches no source is removed and reported. A point letter is accepted only if it appears in that source's text. A reply with no citation left becomes the fixed decline, unless it says that the sources do not answer the question.
9. **Show the sources.** The text under each cited tag is read from the index, never taken from the model. A tag cited once is looked up by its exact citation (`rag/lookup.py`), so a cited point shows that point.

Filters on version, unit type and number are exact metadata filters applied to both searches.

### Tuning and checking

`evaluation/retrieval_questions.json` holds 22 questions with the citations that answer them, written from the Act's text, and 14 questions it does not answer. Each set is split in half. Settings were chosen by looking at the tuning half only (q01 to q11, q23 to q29). The checking half (q12 to q22, q30 to q36) is reported next to it but was not used to choose a setting. No rule in the code is written for a test question.

### What each search step adds

Retrieval measured on the 22 answerable questions, all setups on the current code: how many have an expected citation first, in the top 5, and in the top 20.

| Setup | Tuning half | Checking half | Time per search |
| --- | --- | --- | --- |
| Meaning search only | 3 / 7 / 9 | 4 / 10 / 10 | ~10 ms |
| Meaning + keyword | 3 / 7 / 9 | 1 / 8 / 11 | ~10 ms |
| Meaning + re-rank | 5 / 9 / 9 | 4 / 9 / 10 | ~375 ms |
| Meaning + keyword + re-rank (used) | 5 / 8 / 9 | 4 / 10 / 11 | ~465 ms |

The re-ranker gives the largest gain: more expected citations ranked first. With the re-ranker, adding keyword search ties on the top 5: it moves the military-use question from outside the top 20 to 2nd, and pushes the chatbot question from 3rd to 9th and the risk management question from 8th to 15th. It is kept because a legal text is searched by its references, which meaning search handles poorly: "What does Article 50(4) require?" finds Article 50(4) 3rd with keyword search and not in the top 6 without it. The reference rewrites in step 1 change no rank on these questions.

### The decline line

The re-ranker's score has no fixed scale, so the line was read from the scores. On the tuning half, answerable questions scored 0.33 or more, except one (below). Questions the Act does not answer split into two groups: clearly unrelated ones at -7.70 or below, and near-topic ones between -4.20 and -1.09. The line sits at -6, the middle of that widest gap. The checking half splits the same way.

The line only blocks clearly unrelated questions before the chat model is called. A near-topic question passes, and the model is told to say when the sources do not answer it, name the closest provisions and ask whether that is what the user meant.

### Results with the chat model

All 36 questions were run through the answer step (`rag/answer.py`) on 18 December 2026 with `deepseek/deepseek-v4.1-flash-1214` through OpenRouter, at temperature 0.

| | Tuning half | Checking half |
| --- | --- | --- |
| Answerable questions answered | 9 / 11 | 11 / 11 |
| Answers citing an expected provision | 8 / 11 | 10 / 11 |
| Other questions declined | 7 / 7 (4 by the line, 3 by the model) | 7 / 7 (5 by the line, 2 by the model) |

The two answerable questions not answered are the everyday-words cases below: the chatbot question was declined by the line, and the question about a company that uses AI by the model. Reading the 22 answers against the cited text found no wrong statement. Two answers say plainly that a provision they needed was not among the sources (Article 6(1), and Article 9(1) to (7)).

### Known limits

- **Everyday words.** A question in words the Act does not use can miss. "Chatbot" ranks Article 50(1) ("AI systems intended to interact directly with natural persons") only 9th and its best score falls below the line, and "a company that uses AI" does not reach "deployer". Both are declined rather than answered wrongly. The agent in Part D writes its own search queries in the Act's terms; if these still fail there, the Article 3 definitions can be added to the query rewrite the same way as the footnote names.
- **A named provision is not always first.** "Annex III point 5" ranks Annex IX point 5 first and Annex III point 5 not in the top 6, and "Article 50(4)" ranks third. An exact lookup by citation (`rag/lookup.py`) exists and will be used for questions that name a provision.
- **No chapter search.** "Chapter III" finds some of its articles through the chapter heading each chunk carries, but not the chapter as a whole: the chapter is stored on every chunk but is not one of the search filters, and the lookup takes citations only.
- **Small test sets.** 22 answerable and 14 unanswerable questions show direction, not precision. The line at -6 should be re-checked whenever the re-ranker or the index changes.
- **One model run.** The chat model results come from one run at temperature 0. Another model may cite or decline differently.
