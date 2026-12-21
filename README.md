# AI Act Compliance Copilot

An EU AI Act compliance copilot: agentic RAG over Regulation (EU) 2024/1689, exposed through an MCP server.

## Architecture

![The pipeline, from the Act on EUR-Lex to the cited answer](docs/architecture_diagram.png)

The picture is a still of [docs/architecture_diagram.html](docs/architecture_diagram.html), an interactive map of the pipeline, from the Act on EUR-Lex to the cited answer. GitHub shows only its source, so download the file and open it in a browser to click through each part.

## Quick start

On a fresh machine with conda and git (Python 3.12; one dependency does not support 3.13 yet):

```bash
git clone https://github.com/eblake90/ai-act-compliance-agent.git
cd ai-act-compliance-agent
conda create -n ai-act python=3.12 && conda activate ai-act
pip install -e .
cp .env.example .env   # then set LLM_API_KEY
ai-act ingest          # about 1 minute the first time
ai-act web             # open http://127.0.0.1:8000
```

The first ingest and the first question may print a Hugging Face warning about unauthenticated requests and `HF_TOKEN`; it is harmless, since the models are public. `ai-act web` uses port 8000, so stop any other copy first.

### With Docker

```bash
cp .env.example .env   # then set LLM_API_KEY
mkdir -p data
docker compose run --rm copilot ingest
docker compose up
```

The web chat is then on http://127.0.0.1:8000. The container runs as user and group 1000, so the files it writes in `data/` are yours; on Linux with another user id, run `export UID GID=$(id -g)` first. `data/` stays on the host, so the index, the models and the audit database outlive the container.

## Environment variables

Settings are read from `.env` (copy `.env.example`). Only `LLM_API_KEY` must be set.

| Variable | Default | What it sets |
| --- | --- | --- |
| `LLM_API_KEY` | none | the key for the chat model's provider; `ask`, `chat`, `web` and `eval` need it |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | any OpenAI-compatible endpoint |
| `LLM_MODEL` | `deepseek/deepseek-v4.1-flash-1214` | the chat model |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | the local embedding model; re-ingest after a change |
| `RERANK_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | the local re-ranking model |
| `WEB_HOST` | `127.0.0.1` | where `ai-act web` listens; the Docker image sets `0.0.0.0` inside the container |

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

Every `ai-act` command keeps its data in `data/` under the folder it is started from, so run them from the project folder. The other commands stop with a message when no index is found there.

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
| `compare_versions` | an article, annex or chapter number | what changed between the 2024 text and the consolidated text, with both wordings, and where a rule moved |
| `application_timeline` | version (consolidated by default) | the dates from which each part of the Act applies, with the clause that says so |
| `search_research_papers` | topic words, quoted phrases kept whole; number of papers | papers from arXiv with title, authors, date, summary and link |

No tool calls a chat model: the agent's model does all the judging. `search_research_papers` calls the arXiv API and waits 3 seconds between requests. The other tools work offline. The choices behind each tool are in [docs/decisions.md](docs/decisions.md#mcp-server-and-tools).

The server also offers a resource and a prompt for people using it from an MCP client:

| Kind | Name | What it gives |
| --- | --- | --- |
| Resource | `ai-act://contents/{version}` | the chapters, sections, articles and annexes of one version, with their numbers and titles |
| Prompt | `compliance_assessment` | a ready-made request for a preliminary assessment of one use case: risk category, the role's duties, when they apply and what the amendment changed |

The agent does not load the prompt. Reads of the resource and the prompt are logged in `mcp_calls` like tool calls.

## Chat with the copilot

```bash
ai-act chat
```

This opens a conversation with the compliance agent. It needs `LLM_API_KEY` in `.env`, as `ai-act ask` does, and runs from the repository folder. The agent starts the MCP server (`ai-act serve`) as a child process and asks it which tools it has, then answers each message by calling those tools: it may classify a use case, list the duties for a role and read the full article in one turn. Follow-up questions use the same conversation. Type `exit` or press Ctrl-D to stop.

The chat prints the AI notice once. For each message it then prints each tool call as it finishes, with its inputs and seconds, then the answer with a citation tag after each claim. Under "Sources" it prints the Act's own text for each citation. Under "Removed" it lists any citation the check took out. A quote of three or more words that is not exact loses its quotation marks.

Every turn is written to an SQLite audit database, `data/audit/audit.db`. Table `turns` holds the time, the session, the model, the question, the answer or the error, the sources, the removed citations, the tokens used and the seconds taken. Table `agent_tool_calls` holds each tool call the agent made in that turn, in order, with its inputs, output, seconds and whether it failed. Table `unquoted` holds the words that lost their quotation marks. The MCP server also logs every call it answers, from any client, in table `mcp_calls`. Rows cannot be changed or deleted through SQL. Any SQLite tool can read the database, for example:

```bash
sqlite3 data/audit/audit.db "SELECT time, question, answer FROM turns ORDER BY id DESC LIMIT 5"
```

The database is git-ignored, since it holds what users typed.

## Chat in the browser

```bash
ai-act web
```

Then open http://127.0.0.1:8000. The page works like the chat apps people already use. There is a box at the bottom, the conversation sits above it, and the saved chats are listed on the left. Several chats can work at once: while one is still answering, you can switch to another or start a new one, and a dot marks the chats that are still working. Each answer shows the tools the agent used, the answer with its citation tags and, under "Sources", the Act's text for each citation with a link to EUR-Lex. When you ask to see a provision, its exact text is pasted from the index in a box with Show more and Copy, never retyped by the model. The AI notice sits under the message box. A switch at the bottom left picks light, dark or System, which follows the computer's own setting. The page listens on this computer only, since it has no login.

Chats are kept in the audit database, `data/audit/audit.db`, so they come back after a refresh or a restart of `ai-act web`, and a reopened chat goes on where it stopped. After a restart the agent gets back the chat's questions and answers, not the full outputs of its earlier tool calls, so it may call a tool again to reread a provision. Only chats started in the browser are listed; `ai-act chat` sessions and evaluation runs are logged in the same database but are not listed among the chats.

When `ai-act eval` has saved a run, the sidebar also lists its conversations under "Evaluation: the agent" and "Evaluation: the model alone". They open as read-only chats with the score on top, so the answers behind the report can be read in full.

## Evaluate

```bash
ai-act eval
ai-act eval --bare
ai-act eval --report
```

`ai-act eval` first runs the search check on `evaluation/test_questions/retrieval_questions.json`, then holds all 41 conversations with the agent: the brief's ten in `sample_questions.json`, our own 16 in `agent_questions.json` and 15 hard ones in `hard_questions.json`, all in `evaluation/test_questions/`. It prints one line per conversation, then the counts for each group: the tuning questions, which were used to improve the agent, and two held-out groups (our own and the hard ones), which no setting was tuned on. Scoring is done by code: the right outcome, the expected citations, a fitting tool, key facts quoted word for word from the Act, and the citations the check removed. `--bare` sends the same questions to the chat model alone, with no tools, for comparison. Answers are saved to `data/eval/`. Each run calls the chat model, so it costs tokens.

Once both runs are saved, each command also writes the report, [evaluation/results/evaluation-report.md](evaluation/results/evaluation-report.md) with a PDF copy beside it. Every number in it comes from the saved results. What code cannot judge, such as an answer that misstates the law, is in `evaluation/results/review.json`, written after reading the answers; the report uses it only for the two runs it names. `--report` rewrites the report without calling the model.

## Technology choices

| Part | Choice | Why |
| --- | --- | --- |
| Source | Publications Office Cellar, both versions | the same official documents as EUR-Lex, without its bot check; only the Official Journal text is authentic |
| Embeddings | `bge-small-en-v1.5` through FastEmbed, on the CPU | runs locally, so the Act and the questions never leave the machine to be embedded |
| Vector store | ChromaDB, on disk | free, no server to run, keeps metadata filters (version, unit type, number) beside the vectors |
| RAG framework | LlamaIndex | builds the index at ingestion and runs the vector search with its metadata filters; one interface over the embedding model and ChromaDB |
| Keyword search | BM25 (`bm25s`), fused with the vectors by reciprocal rank | article and point numbers are matched exactly and legal terms by their word stem, which embeddings can miss |
| Re-ranking | `ms-marco-MiniLM-L-6-v2` cross-encoder, local | reads the question and each passage together, so the best five are chosen more carefully |
| Tools | official MCP Python SDK, over stdio | typed inputs and outputs that any MCP client can use; no port to open |
| Agent | Microsoft Agent Framework | built-in MCP tools, tool-call limits and middleware for the audit log; fits a Microsoft and Azure stack |
| Chat model | DeepSeek V4.1 Flash on OpenRouter, through the OpenAI-compatible API | cheap for development; switching to Azure OpenAI in an EU region is a change to `.env` and the client |
| Audit log | SQLite, rows that cannot be changed or deleted through SQL | in the standard library, one file, enough for one machine; Azure SQL in production |
| Web chat | Starlette and one plain HTML page | no front-end build step; each tool call shows as it finishes |

The reasons behind each step, and its known limits, are in [docs/decisions.md](docs/decisions.md).

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## Assumptions

- EUR-Lex answers scripts with a bot check, so ingestion downloads the same official documents from the Publications Office Cellar service. Citations still link to the EUR-Lex pages.
- The consolidated text is a documentation tool with no legal effect. Only the text published in the Official Journal is authentic, so both versions are indexed and every chunk says which one it comes from.
