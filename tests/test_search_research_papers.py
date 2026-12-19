from urllib.error import URLError

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from ai_act_copilot.mcp_server import search_research_papers as papers_tool
from ai_act_copilot.mcp_server.search_research_papers import search_research_papers

FEED = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2401.00001v1</id>
    <published>2024-01-02T10:00:00Z</published>
    <title>Emotion Recognition
      at Work</title>
    <summary>  A study of emotion
      recognition at work.  </summary>
    <author><name>A. Author</name></author>
    <author><name>B. Author</name></author>
  </entry>
</feed>"""


@pytest.fixture
def asked(monkeypatch):
    """Answer every arXiv request with FEED; record the parameters asked for."""
    calls = []

    def fake_fetch(parameters):
        calls.append(parameters)
        return FEED

    monkeypatch.setattr(papers_tool, "_fetch", fake_fetch)
    return calls


def test_papers_come_back_as_plain_fields_with_a_note_that_they_are_not_law(asked):
    result = search_research_papers("emotion recognition", 3)

    assert result["papers"] == [
        {
            "title": "Emotion Recognition at Work",
            "authors": ["A. Author", "B. Author"],
            "published": "2024-01-02",
            "summary": "A study of emotion recognition at work.",
            "url": "https://arxiv.org/abs/2401.00001v1",
        }
    ]
    assert "not the law" in result["note"]


def test_every_word_and_quoted_phrase_must_appear(asked):
    search_research_papers('"AI Act" (emotion) recognition', 3)

    assert asked == [
        {"search_query": 'all:"AI Act" AND all:emotion AND all:recognition', "max_results": 3}
    ]


def test_an_unreachable_arxiv_is_a_clear_error(monkeypatch):
    def offline(request, timeout):
        raise URLError("offline")

    monkeypatch.setattr(papers_tool, "urlopen", offline)
    monkeypatch.setattr(papers_tool, "PAUSE", 0.0)

    with pytest.raises(ToolError, match="arXiv could not be reached"):
        search_research_papers("emotion recognition")
