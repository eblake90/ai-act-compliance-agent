"""Download both versions of the AI Act, once, to data/raw."""

import urllib.request
from pathlib import Path

from ai_act_copilot.config import RAW_DIR

# EUR-Lex shows scripts a bot check, so we fetch the same official documents from
# the Publications Office's Cellar service instead.
CELLAR_URL = "https://publications.europa.eu/resource/celex/{celex}"
HEADERS = {"Accept": "application/xhtml+xml", "Accept-Language": "eng"}


def download(celex: str) -> Path:
    """Save one version of the Act to data/raw, unless it is already there.

    Input: a CELEX id, such as "32024R1689".
    Output: the path of the saved XHTML file.
    Why: the raw file is our bronze copy, so we download it once and reuse it.
    """
    path = RAW_DIR / f"{celex}.html"
    if path.exists():
        return path
    request = urllib.request.Request(CELLAR_URL.format(celex=celex), headers=HEADERS)
    with urllib.request.urlopen(request, timeout=60) as response:
        body = response.read()
    if not body.strip():
        raise RuntimeError(f"Empty response for {celex}: the server may be showing a bot check.")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path
