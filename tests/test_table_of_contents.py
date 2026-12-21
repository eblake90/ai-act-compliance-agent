from ai_act_copilot.mcp_server import table_of_contents as contents_module
from ai_act_copilot.mcp_server.table_of_contents import table_of_contents


def chunk(unit_type, number, title="", chapter="", section="", version="original"):
    """Return the metadata of one stored chunk, with only the fields the outline reads."""
    return {
        "version": version,
        "unit_type": unit_type,
        "number": number,
        "title": title,
        "chapter": chapter,
        "chapter_title": f"Chapter {chapter} title" if chapter else "",
        "section": section,
        "section_title": f"Section {section} title" if section else "",
    }


CHUNKS = [  # out of the Act's order and repeated, as the index returns them
    chunk("article", "10", "Data", "III", "2"),
    chunk("article", "6", "Classification", "III", "1"),
    chunk("article", "6", "Classification", "III", "1"),
    chunk("article", "4", "AI literacy", "I"),
    chunk("article", "4a", "Special data", "I"),
    chunk("annex", "IX", "Registration - Section A"),
    chunk("annex", "IV", "Technical documentation"),
    chunk("annex", "XIV", "Large-scale IT systems"),
    chunk("recital", "2"),
    chunk("recital", "1"),
    chunk("recital", "1"),
    chunk("document", ""),
]


class Stored:
    """A stand-in for the index: returns the chunks of the version asked for."""

    def get(self, where, include):
        return {"metadatas": [c for c in CHUNKS if c["version"] == where["version"]]}


def test_outline_lists_chapters_sections_articles_and_annexes_in_the_acts_order(monkeypatch):
    monkeypatch.setattr(contents_module, "default_collection", Stored)

    outline = table_of_contents("original")

    assert outline["recitals"] == 2
    assert outline["chapters"] == [
        {
            "chapter": "I",
            "title": "Chapter I title",
            "sections": [
                {
                    "section": "",
                    "title": "",
                    "articles": [
                        {"number": "4", "title": "AI literacy"},
                        {"number": "4a", "title": "Special data"},
                    ],
                }
            ],
        },
        {
            "chapter": "III",
            "title": "Chapter III title",
            "sections": [
                {
                    "section": "1",
                    "title": "Section 1 title",
                    "articles": [{"number": "6", "title": "Classification"}],
                },
                {
                    "section": "2",
                    "title": "Section 2 title",
                    "articles": [{"number": "10", "title": "Data"}],
                },
            ],
        },
    ]
    assert outline["annexes"] == [
        {"number": "IV", "title": "Technical documentation"},
        {"number": "IX", "title": "Registration"},
        {"number": "XIV", "title": "Large-scale IT systems"},
    ]


def test_a_version_without_recitals_counts_none(monkeypatch):
    monkeypatch.setattr(contents_module, "default_collection", Stored)

    assert table_of_contents("consolidated")["recitals"] == 0
