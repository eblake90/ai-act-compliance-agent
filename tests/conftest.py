import pytest

from ai_act_copilot import audit_log


@pytest.fixture(autouse=True)
def audit_db(monkeypatch, tmp_path):
    """Give every test its own audit database, so none writes to data/."""
    path = tmp_path / "audit.db"
    monkeypatch.setattr(audit_log, "AUDIT_DB", path)
    return path
