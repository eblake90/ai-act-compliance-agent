import asyncio
import uuid
from typing import get_args

import chromadb
import pytest
from chromadb.config import Settings
from llama_index.core.embeddings import MockEmbedding
from mcp import Client

from ai_act_copilot.ingestion.index import index_units
from ai_act_copilot.ingestion.parse import UNIT_KEYS
from ai_act_copilot.mcp_server import list_obligations as obligations
from ai_act_copilot.mcp_server.copilot_server import server
from ai_act_copilot.mcp_server.list_obligations import RiskCategory, Role, list_obligations


def article(number: str, paragraph: str, chapter_title: str, section_title: str, text: str) -> dict:
    """Return one stored paragraph of the consolidated text, as the parser would."""
    fields = {"version": "consolidated", "unit_type": "article", "number": number}
    fields |= {"paragraph": paragraph, "title": f"Article {number} title", "text": text}
    fields |= {"chapter_title": chapter_title, "section_title": section_title}
    fields |= {"citation": f"Article {number}({paragraph})", "source_url": "u"}
    return {key: fields.get(key, "") for key in UNIT_KEYS}


BANS, HIGH, OPEN = "Prohibited AI practices", "High-risk AI systems", "Transparency obligations"
NEEDS, DUTIES = "Requirements for high-risk AI systems", "Obligations of providers and deployers"
UNITS = [
    article("5", "1", BANS, "", "1. The following AI practices shall be prohibited."),
    article("13", "1", HIGH, NEEDS, "1. Systems shall be designed so that deployers can use them."),
    article("16", "", HIGH, DUTIES, "Providers of high-risk AI systems shall:"),
    article(
        "17", "1", HIGH, DUTIES, "1. Providers shall put a quality management system in place."
    ),
    article(
        "25",
        "1",
        HIGH,
        DUTIES,
        "1. Any distributor, importer, deployer or other third-party "
        "shall be considered to be a provider.",
    ),
    article("26", "2", HIGH, DUTIES, "2. Deployers shall assign human oversight."),
    article("26", "1", HIGH, DUTIES, "1. Deployers shall use the system as the provider says."),
    article(
        "27",
        "2",
        HIGH,
        DUTIES,
        "2. The deployer may rely on assessments by the provider. "
        "Where things change, the deployer shall update the information.",
    ),
    article("50", "1", OPEN, "", "1. Providers shall inform people."),
    article("50", "3", OPEN, "", "3. Deployers of an emotion system shall inform people."),
    article("50", "4", OPEN, "", "4. Deployers of a deep fake shall disclose it."),
    article(
        "50", "5", OPEN, "", "5. The information referred to in paragraphs 1 to 4 shall be clear."
    ),
    article("50", "7", OPEN, "", "7. The AI Office shall encourage codes of practice."),
]


@pytest.fixture(autouse=True)
def stored(monkeypatch):
    """Index UNITS in a new in-memory collection and let the tool read it."""
    client = chromadb.EphemeralClient(Settings(anonymized_telemetry=False))
    collection = client.create_collection(f"test_{uuid.uuid4().hex}")
    index_units(UNITS, collection, MockEmbedding(embed_dim=8), lambda text: len(text.split()))
    monkeypatch.setattr(obligations, "default_collection", lambda: collection)


def citations(role: str, risk_category: str) -> list[str]:
    """Return the citations list_obligations gives for a role and a category."""
    return [o["citation"] for o in list_obligations(role, risk_category)["obligations"]]


def test_high_risk_duties_are_the_duties_section_articles_that_name_the_role_before_shall():
    assert citations("deployer", "high-risk") == ["Article 25", "Article 26", "Article 27"]
    assert citations("provider", "high-risk") == ["Article 16", "Article 17"]  # not 13 or 27
    assert citations("importer", "high-risk") == ["Article 25"]
    article_26 = list_obligations("deployer", "high-risk")["obligations"][1]
    assert article_26["text"].splitlines()[0].startswith("1. ")


def test_transparency_duties_are_the_role_paragraphs_and_the_paragraphs_that_govern_them():
    assert citations("deployer", "transparency obligations") == [
        "Article 50(3)",
        "Article 50(4)",
        "Article 50(5)",
    ]
    assert citations("provider", "transparency obligations") == ["Article 50(1)", "Article 50(5)"]


def test_prohibited_practices_apply_to_every_role():
    assert citations("importer", "prohibited") == ["Article 5"]


def test_a_role_with_no_listed_duties_gets_an_empty_list_and_a_pointer_to_other_duties():
    result = list_obligations("distributor", "minimal risk")

    assert result["obligations"] == []
    assert result["note"].startswith("The Act sets no minimal risk duties for distributors. ")
    assert "AI literacy" in result["note"]
    assert citations("importer", "transparency obligations") == []


@pytest.mark.parametrize("risk_category", get_args(RiskCategory))
@pytest.mark.parametrize("role", get_args(Role))
def test_every_role_and_category_passes_the_servers_output_check(role, risk_category):
    """Through the server, as the agent calls it: each result must match its declared shape."""

    async def run():
        async with Client(server) as client:
            return await client.call_tool(
                "list_obligations", {"role": role, "risk_category": risk_category}
            )

    result = asyncio.run(run())

    assert not result.is_error
    assert all("located_in" in o for o in result.structured_content["obligations"])
