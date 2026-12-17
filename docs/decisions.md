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
