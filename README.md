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

## Tests

```bash
pytest
ruff check .
```

## Assumptions

- EUR-Lex answers scripts with a bot check, so ingestion downloads the same official documents from the Publications Office Cellar service. Citations still link to the EUR-Lex pages.
- The consolidated text is a documentation tool with no legal effect. Only the text published in the Official Journal is authentic, so both versions are indexed and every chunk says which one it comes from.
