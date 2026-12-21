# AI Act Compliance Copilot

An EU AI Act compliance copilot: agentic RAG over Regulation (EU) 2024/1689, exposed through an MCP server.

## Setup

```bash
conda create -n ai-act python=3.12 && conda activate ai-act
pip install -e ".[dev]"
```

## Build the index

```bash
ai-act ingest
```

This downloads two versions of the AI Act to `data/raw/`, splits them into recitals, article paragraphs and annex points with their footnotes, embeds each one locally with `BAAI/bge-small-en-v1.5`, and stores them in ChromaDB under `data/index/`. Running it again reuses the downloaded files and replaces the stored chunks, so it never creates duplicates.

| Version | Source | Chunks |
| --- | --- | --- |
| `original` | [Official Journal text, 12 July 2024](https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng) | 1,017 |
| `consolidated` | [Consolidated text, 27 July 2026](https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng) | 891 |

Expected output:

```
original: 1017 chunks (685 article, 195 recital, 136 annex, 1 document)
original: left out on purpose: page header and footer lines (7), preamble lines (3), signature lines (6)
consolidated: 891 chunks (751 article, 139 annex, 1 document)
consolidated: left out on purpose: page header and footer lines (1), amendment list headings and markers (6)
```

The first run downloads about 2 MB of XHTML and the 65 MB embedding model, which is cached in `data/models/`. Later runs take about 30 seconds. The chunking strategy is explained in [docs/decisions.md](docs/decisions.md).

The embedding model can be changed with `EMBED_MODEL` in `.env` (see `.env.example`). Delete `data/index/` and run `ai-act ingest` again afterwards, since vectors from two models cannot share one index.

## Ask a question

Answers come from a chat model reached through an OpenAI-compatible API. Copy `.env.example` to `.env` and set `LLM_API_KEY`; `LLM_BASE_URL` and `LLM_MODEL` choose the provider and model.

```bash
ai-act ask "Can an employer use AI to recognise the emotions of its staff?"
```

```
AI assistant for the EU AI Act. Answers are preliminary and not legal advice.

No, as a rule it is prohibited. The placing on the market, putting into service for that purpose, or use of AI systems to infer the emotions of a natural person in the workplace and in education institutions is a prohibited practice, except where the system is intended to be put in place or on the market for medical or safety reasons [Article 5(1), point (f), consolidated].

The reasons given are the imbalance of power in the work context and the intrusive nature of such systems, which could lead to detrimental or unfavourable treatment of certain persons or whole groups; the prohibition does not cover systems placed on the market strictly for medical or safety reasons, such as systems intended for therapeutic use [Recital 44, original].

An emotion recognition system is one that identifies or infers emotions or intentions of natural persons on the basis of their biometric data [Article 3, point (39), original, consolidated]. This covers emotions such as happiness, sadness, anger or surprise, but not physical states such as pain or fatigue, and not the mere detection of readily apparent expressions, gestures or movements unless these are used to identify or infer emotions [Recital 18, original].

Where an emotion recognition system is used lawfully, its deployers must inform the natural persons exposed to it that it is operating and process personal data in line with the applicable data protection rules [Article 50(3), original, consolidated].

Sources:
[Article 5(1), consolidated]
    1. The following AI practices shall be prohibited: (f) the placing on the market,
    the putting into service for this specific purpose, or the use of AI systems to
    infer emotions of a natural person in the areas of workplace and education
    institutions, except where the use of the AI system is intended to be put in place
    …
[Recital 44, original]
    There are serious concerns about the scientific basis of AI systems aiming to
    identify or infer emotions, particularly as expression of emotions vary considerably
    across cultures and situations, and even within a single individual. Among the key
    shortcomings of such systems are the limited reliability, the lack of specificity
    …
[Article 3, point (39), original, consolidated]
    (39) ‘emotion recognition system’ means an AI system for the purpose of identifying
    or inferring emotions or intentions of natural persons on the basis of their
    biometric data;
[Recital 18, original]
    The notion of ‘emotion recognition system’ referred to in this Regulation should be
    defined as an AI system for the purpose of identifying or inferring emotions or
    intentions of natural persons on the basis of their biometric data. The notion
    refers to emotions or intentions such as happiness, sadness, anger, surprise,
    …
[Article 50(3), original, consolidated]
    3. Deployers of an emotion recognition system or a biometric categorisation system
    shall inform the natural persons exposed thereto of the operation of the system, and
    shall process the personal data in accordance with Regulations (EU) 2016/679 and
    (EU) 2018/1725 and Directive (EU) 2016/680, as applicable. This obligation shall not
    …
```

Each claim ends with a citation tag. The text under each source is read from the index, not written by the model, so a reader can check every claim against the Act's own words. A question the Act's text does not answer is declined instead of guessed: with a fixed reply when nothing close is found, or with the model saying that the sources do not answer it. `--version`, `--type` and `--number` limit the search, for example `--version original` or `--type annex --number III`.

## The MCP server

```bash
ai-act serve
```

This starts an MCP server on stdin and stdout, so any MCP client can start it, list its tools and call them. Run it from the repository folder, since it reads the index from `data/index/`. A client that takes a command can use:

```json
{"command": "ai-act", "args": ["serve"]}
```

Each tool has a typed input schema and a structured output, and its description tells the calling model when to use it. Every result names the citation, the version and a link to EUR-Lex.

| Tool | Input | Returns |
| --- | --- | --- |
| `search_ai_act` | a question; optional version, unit type, number, top_k | the best-matching provisions as whole units, or none and a note when the Act has no good match |
| `get_article` | an article or annex number; version (consolidated by default) | the full text of the article or annex, in the Act's order |
| `classify_use_case` | a description of the AI system; optional sector | the full text of the provisions that decide the risk category, from which the agent's model picks the category and a confidence |
| `list_obligations` | a role (provider, deployer, importer, distributor) and a risk category | the provisions that set that role's duties |
| `compare_versions` | an article, annex or chapter number | what changed between the 2024 text and the consolidated text, with both wordings |
| `application_timeline` | version (consolidated by default) | the dates from which each part of the Act applies, with the clause that says so |
| `search_research_papers` | topic words, quoted phrases kept whole; number of papers | papers from arXiv with title, authors, date, summary and link |

No tool calls a chat model: the agent's model does all the judging. `search_research_papers` calls the arXiv API and waits 3 seconds between requests. The other tools work offline. The choices behind each tool are in [docs/decisions.md](docs/decisions.md#mcp-server-and-tools).

## Chat with the copilot

```bash
ai-act chat
```

This opens a conversation with the compliance agent. It needs `LLM_API_KEY` in `.env`, as `ai-act ask` does, and runs from the repository folder. The agent starts the MCP server (`ai-act serve`) as a child process and asks it which tools it has, then answers each message by calling those tools: it may classify a use case, list the duties for a role and read the full article in one turn. Follow-up questions use the same conversation. Type `exit` or press Ctrl-D to stop.

The chat prints the AI notice once. For each message it then prints each tool call as it finishes, with its inputs and seconds, then the answer with a citation tag after each claim. Under "Sources" it prints the Act's own text for each citation. Under "Removed" it lists any citation the check took out.

Every turn is written to an SQLite audit database, `data/audit/audit.db`. Table `turns` holds the time, the session, the model, the question, the answer or the error, the sources, the removed citations, the tokens used and the seconds taken. Table `agent_tool_calls` holds each tool call the agent made in that turn, in order, with its inputs, output, seconds and whether it failed. The MCP server also logs every call it answers, from any client, in table `mcp_calls`. Rows cannot be changed or deleted through SQL. Any SQLite tool can read the database, for example:

```bash
sqlite3 data/audit/audit.db "SELECT time, question, answer FROM turns ORDER BY id DESC LIMIT 5"
```

The database is git-ignored, since it holds what users typed.

## Measure retrieval

```bash
python -m ai_act_copilot.evaluation.retrieval_evaluation
```

This searches the index with the questions in `evaluation/test_questions/retrieval_questions.json` and prints the rank of the first expected citation and the best score for each question. See [docs/decisions.md](docs/decisions.md#retrieval-and-answers) for how the numbers were used.

## Tests

```bash
pytest
ruff check .
```

## Assumptions

- EUR-Lex answers scripts with a bot check, so ingestion downloads the same official documents from the Publications Office Cellar service. Citations still link to the EUR-Lex pages.
- The consolidated text is a documentation tool with no legal effect. Only the text published in the Official Journal is authentic, so both versions are indexed and every chunk says which one it comes from.
