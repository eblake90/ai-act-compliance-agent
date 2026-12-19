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
- **Deleted provisions.** A provision that the amending regulation deleted has no consolidated chunk and is not flagged in the index. There are four: Article 10(5), Annex I Section A point 1, and Annex VIII Section B points 7 and 9. The MCP tool `compare_versions` reports them as deleted. It compares by citation, so a renumbering, as when Article 4 became Article 4(1) to (3), shows as one unit deleted and new ones inserted.
- **Layout dependence.** The parser relies on the element ids and classes of the current Cellar XHTML. A new consolidated version should be checked against the "left out" report and the chunk counts before it is trusted.
- **Fixed consolidated version.** The consolidated text is pinned in `config.py` by its CELEX number (`02024R1689-20260727`), and nothing checks for a newer one. Updating means changing that number and running `ai-act ingest`; every tool then reads the new text. In production, a scheduled job would ask the Publications Office's Cellar SPARQL endpoint for the latest consolidated version, ingest it into a separate index, run the evaluation set, and switch over only if it passes.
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
- **A named provision is not always first.** "Annex III point 5" ranks Annex IX point 5 first and Annex III point 5 not in the top 6, and "Article 50(4)" ranks third. The MCP tool `get_article` fetches a named article or annex by exact lookup instead of a search.
- **No chapter search.** "Chapter III" finds some of its articles through the chapter heading each chunk carries, but not the chapter as a whole: the chapter is stored on every chunk but is not one of the search filters, and the lookup takes citations only.
- **Small test sets.** 22 answerable and 14 unanswerable questions show direction, not precision. The line at -6 should be re-checked whenever the re-ranker or the index changes.
- **One model run.** The chat model results come from one run at temperature 0. Another model may cite or decline differently.

## MCP server and tools

### The server

The server uses the official MCP Python SDK (version 2, whose `MCPServer` class was called `FastMCP` in version 1) and talks over stdio. Each tool is a plain Python function in its own file in `mcp_server/`, named after the tool. The SDK builds the input schema from the type hints and `Field` limits, and the output schema from the returned `TypedDict`. The function's docstring is the description the calling model reads. The server logs only warnings, because a stdio client may show the server's error stream to its user.

The tools are thin. They call the retrieval and lookup code from Part B and add only what their job needs, so a fix to search or lookup reaches every tool. No tool writes an answer: the calling agent writes it from what the tools return.

All numbers below come from runs on 18 December 2026 against the index built from both versions.

### search_ai_act

The same search as `ai-act ask`: meaning and keyword search, merged and re-ranked, with pieces of split units replaced by the whole unit. Every hit scoring below the decline line (-6) is dropped, not only when the best hit is weak, since weak hits only cost the caller's context. A search for biometric systems in Annex III returned 5 hits before this rule and 1 after it, Annex III point 1; the other four scored between -10.5 and -11.0. When nothing is left, the result is empty with a note telling the model not to answer from memory; a question on Maltese tax law returns that. Calls take 0.3 to 1.1 seconds.

### get_article

An exact lookup by label, not a search, so it returns the whole article or annex and nothing else, its paragraphs or points in the Act's order. It reads the consolidated text unless asked otherwise. If the number exists only in the other version, the error says so: Article 4a is only in the consolidated text. Annex numbers can be given in digits ("3" is Annex III). Calls take about 0.1 seconds.

### classify_use_case

The tool calls no chat model. It returns the provisions that decide the category, Articles 5, 6 and 50 and Annexes I and III of the consolidated text, read from the index (about 7,800 tokens), with the user's description, the five category names and a notice that the result is a preliminary classification for review by a lawyer. The rules for choosing a category and a confidence are in the agent's instructions, not in the tool's result, so the agent never follows instructions that arrive inside a tool result. They ask for follow-up questions in everyday words when the description leaves out a fact that would change the category, since the user only sees a text box. The cost is that the provisions enter the agent's conversation on each classification.

A first version made the model call inside the tool, with the same provisions and rules. Eight described use cases with known answers all got the expected category: CV screening for hiring is high-risk under Article 6(2) and Annex III point 4(a); a customer service chatbot falls under the transparency duty in Article 50(1); a webcam that reads employees' emotions is prohibited by Article 5(1)(f); social scoring by a public authority is prohibited by Article 5(1)(c); "an AI tool that helps our HR team" is unclear, with four questions about what the tool does. The judging moved to the agent so that the MCP server never calls a chat model: every model call starts from the agent.

### list_obligations

The duties are found from the Act's wording, not from a list of article numbers. For high-risk systems the tool reads the section "Obligations of providers and deployers of high-risk AI systems and other parties" (Articles 16 to 27) and keeps an article for a role when a sentence names the role before "shall". A role named after "shall" is someone the duty is owed to: Article 26(5) says deployers "shall ... inform the provider", so Article 26 is not a provider duty. For transparency it does the same paragraph by paragraph in Article 50, and adds a paragraph that names no role but governs the role's paragraphs ("The information referred to in paragraphs 1 to 4 shall ..."). Prohibited practices (Article 5) apply to every role.

| Role | High-risk | Transparency |
| --- | --- | --- |
| Provider | Articles 16 to 22, 25 | Article 50(1), (2), (5), (6) |
| Deployer | Articles 25, 26, 27 | Article 50(3), (4), (5), (6) |
| Importer | Articles 23, 25 | none |
| Distributor | Articles 24, 25 | none |

Calls take under 0.15 seconds.

### compare_versions

Compares an article or annex unit by unit: a unit only in the consolidated text is inserted, one only in the original is deleted, and one whose words differ is amended. Differences in spacing alone are not changes. Article 6 has 3 of 11 units changed, all inserted (6(1a) to 6(1c)); Article 26 and Annex III are unchanged; Annex VIII Section B lost points 7 and 9. Run over every article and annex, 49 units come out amended. Three of them differ in punctuation only: in two, a point next to them was added or deleted, so a full stop became a semicolon or the other way round, which is a real change; in Article 78(1), one source file has a space before a semicolon. This also covers the deleted provisions noted under ingestion.

### application_timeline

Reads Article 113 ("Entry into force and application") of the chosen version and returns one milestone per date found in it, earliest first, with whether it already applies or is still upcoming and the clause the date sits in. The consolidated text gives 7 dates, from 2 February 2025 to 2 August 2028; the original gives 4. The tool shows the postponement of the high-risk rules: 2 August 2027 in the original, 2 December 2027 (Annex III) and 2 August 2028 (Annex I) in the consolidated text.

### search_research_papers

Calls the arXiv API with the standard library, so it needs no extra package. Every word and every quoted phrase must appear: without quotes, "AI Act" also matches any paper containing "act", and joining words with OR gave over 100,000 hits per query. Results keep arXiv's relevance order: newest-first was tried and let in recent papers that barely matched. Requests are spaced at least 3 seconds apart, as arXiv's terms of use ask. `"AI Act" high-risk` returns five papers on high-risk systems under the Act; Maltese tax law returns none. Every result is marked as research, not law.

### Known limits

- **Relative paths.** The server reads `data/index/` from the folder it starts in, so a client must start it from the repository folder.
- **Classification results.** The eight cases above ran once each at temperature 0: first with the model called inside the tool, then with the same model applying the agent's instructions to the tool's result. Both runs gave the expected category in all eight. Some agent replies wrote citation ranges, such as "Article 50(1)–(4)", instead of single provisions.
- **Classification covers the risk rules only.** It does not return the Act's scope (Article 2, such as the exclusions for military use and research), the definition of an AI system (Article 3) or the rules for general-purpose AI models (Articles 51 onwards). A question about those goes to `search_ai_act`. The five provisions are a fixed list: a change inside them is read after the next ingest, but a new article added next to them by a later amendment is not.
- **Obligations outside one section.** A provider's duties in other parts of the Act, such as conformity assessment (Article 43) and registration (Article 49), are not listed; Article 16 points to them and the tool's note says to search for them. Article 50(6), a clause saying Chapter III still applies, is listed though it sets no duty.
- **Dates outside Article 113.** Transitional dates in other articles, such as for systems already on the market, are not in the timeline. An exception with no date of its own in Article 113, such as Article 101, gets no milestone.
- **Plain research queries.** The search is arXiv's keyword search, so results depend on the query the agent writes. In a live check, queries with a quoted phrase in the Act's terms returned 10 of 10 papers on topic (`"AI Act" high-risk`, `"AI Act" "general-purpose AI"`), while plain "conformity assessment" returned 1 of 5, the rest on measurement and engineering. Because every word must appear, one word too many can return nothing: `"emotion recognition" workplace` found no paper. Re-ranking a larger set of keyword matches with the Part B re-ranker would order them by meaning.
