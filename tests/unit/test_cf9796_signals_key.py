"""CF-97-96 (D-118): GET /api/v1/signals/current needs the API key; the runbook check sends it."""

from __future__ import annotations

import hashlib
import secrets
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.config import get_settings

_RUNBOOK = Path(__file__).resolve().parents[2] / "docs/runbooks/cf2401-live-context.md"
_URL = "/api/v1/signals/current"


def _client(monkeypatch: pytest.MonkeyPatch, *, auth: bool) -> tuple[TestClient, str]:
    key = secrets.token_hex(16)  # made here, never stored
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://x:x@localhost:5432/x")
    monkeypatch.setenv("REQUIRE_API_AUTH", "true" if auth else "false")
    monkeypatch.setenv("API_KEY_HASH", hashlib.sha256(key.encode()).hexdigest())
    get_settings.cache_clear()
    from api.main import create_app

    return TestClient(create_app()), key


def test_with_auth_on_the_route_needs_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    client, key = _client(monkeypatch, auth=True)
    assert client.get(_URL).status_code == 401
    ok = client.get(_URL, headers={"X-API-Key": key})
    assert ok.status_code == 200 and "fearGreedIndex" in ok.json()
    get_settings.cache_clear()


def test_with_auth_off_the_route_is_open_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client(monkeypatch, auth=False)
    assert client.get(_URL).status_code == 200
    get_settings.cache_clear()


def test_the_stage_1_daily_check_sends_the_key_quietly() -> None:
    lines = _RUNBOOK.read_text().splitlines()
    line = next(x for x in lines if x.startswith("**Daily during Stage 1**"))
    assert "curl -q -fsS -H @<(hdrs api) https://<FQDN>/api/v1/signals/current" in line
    assert "`hdrs` is defined in docs/runbooks/dashboard-cannot-stop-a-run.md" in line
