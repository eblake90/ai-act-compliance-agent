"""Settings read from the environment, plus fixed paths and sources."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

RAW_DIR = Path("data/raw")
INDEX_DIR = Path("data/index")
MODEL_DIR = Path("data/models")  # local model cache; the default in /tmp is lost on reboot
AUDIT_DB = Path("data/audit/audit.db")  # every chat turn and tool call; holds what users typed
COLLECTION = "ai_act"
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
# Any OpenAI-compatible chat API; the key is read from .env and never stored in code.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek/deepseek-v4.1-flash-1214")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
# Where `ai-act web` listens: this computer only, unless a container must reach it from outside.
WEB_HOST = os.getenv("WEB_HOST", "127.0.0.1")
# Shown before any generated text, so the reader knows it comes from an AI system.
NOTICE = "AI assistant for the EU AI Act. Answers are preliminary and not legal advice."

# Two versions of Regulation (EU) 2024/1689: the text as published, and the latest
# consolidated text with amendments. "url" is the human page used in citations.
VERSIONS: dict[str, dict[str, str]] = {
    "original": {
        "celex": "32024R1689",
        "url": "https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng",
    },
    "consolidated": {
        "celex": "02024R1689-20260727",
        "url": "https://eur-lex.europa.eu/eli/reg/2024/1689/2026-07-27/eng",
    },
}
