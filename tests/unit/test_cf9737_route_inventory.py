"""CF-97-37 patch 37-A: route-inventory guard and the generated route list.

``tests/fixtures/api_routes_v1.json`` is the interface to the BFF patch (37-B): one
entry per ``/api/v1`` route with its method, path template and dependency class.
This test regenerates the list from ``app.routes`` and fails when the checked-in
file is stale.  Regenerate with ``CF9737_WRITE_ROUTES=1 pytest <this file>``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute
from starlette.routing import Mount, WebSocketRoute

from api.auth import require_api_key
from api.config import get_settings
from api.deps import require_admin

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "api_routes_v1.json"

#: Routes under /api/v1 that are deliberately unauthenticated: exact (method, path) pairs, the
#: reason and the decision that allows them.  No prefix matching: a new route, or a second method
#: on a listed path, fails the guard until it is added here (or gets a dependency).
OPEN_ROUTES: dict[tuple[str, str], str] = {
    ("GET", "/api/v1/metrics"): (
        "D-118: keyless in-app; answered 404 by Caddy at the edge (CF-97-34 option A); "
        "removal is CF-97-34 option C"
    ),
}


@pytest.fixture()
def app(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    for k in ("ENVIRONMENT", "REQUIRE_API_AUTH", "API_KEY_HASH", "DEBUG"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PROMETHEUS_ENABLED", "false")
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://x:x@localhost:5432/x")
    get_settings.cache_clear()
    from api.main import create_app

    yield create_app()
    get_settings.cache_clear()


def _calls(dep: Dependant) -> set[Any]:
    found = {dep.call}
    for sub in dep.dependencies:
        found |= _calls(sub)
    return found


def _dependency_class(route: APIRoute) -> str:
    calls = _calls(route.dependant)
    key, admin = require_api_key in calls, require_admin in calls
    return {(True, True): "key+admin", (True, False): "key", (False, True): "admin"}.get(
        (key, admin), "none"
    )


def _inventory(app: Any) -> list[dict[str, str]]:
    rows = [
        {"method": m, "path": r.path, "dependency": _dependency_class(r)}
        for r in app.routes
        if isinstance(r, APIRoute) and r.path.startswith("/api/v1")
        for m in sorted(r.methods or ())
        if m not in ("HEAD", "OPTIONS")
    ]
    return sorted(rows, key=lambda x: (x["path"], x["method"]))


def test_generated_route_list_is_current(app: Any) -> None:
    rows = _inventory(app)
    assert len(rows) >= 30  # non-vacuous: the real app (37 routes at a7c6b9e)
    text = json.dumps(rows, indent=1, sort_keys=True) + "\n"
    if os.environ.get("CF9737_WRITE_ROUTES") == "1":
        FIXTURE.write_text(text)
    assert FIXTURE.read_text() == text, "tests/fixtures/api_routes_v1.json is stale"


def _unlisted(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Keyless pairs that are not listed, plus listed pairs that are no longer keyless."""
    keyless = {(r["method"], r["path"]) for r in rows if r["dependency"] == "none"}
    return sorted(keyless ^ set(OPEN_ROUTES))


def _with(app: Any, method: str, path: str) -> list[dict[str, str]]:
    return [*_inventory(app), {"method": method, "path": path, "dependency": "none"}]


def test_every_api_v1_route_is_authenticated_or_listed_open(app: Any) -> None:
    assert _unlisted(_inventory(app)) == []
    assert _unlisted(_with(app, "GET", "/api/v1/metrics/extra")) == [
        ("GET", "/api/v1/metrics/extra")
    ]
    assert _unlisted(_with(app, "POST", "/api/v1/metrics")) == [("POST", "/api/v1/metrics")]
    assert all(re.search(r"\bD-\d{3}\b", why) for why in OPEN_ROUTES.values())  # a decision ID


def test_known_dependency_classes(app: Any) -> None:
    by = {(r["method"], r["path"]): r["dependency"] for r in _inventory(app)}
    assert by[("GET", "/api/v1/runs")] == "key"
    assert by[("GET", "/api/v1/emergency/kill-switch")] == "key"
    assert "key+admin" in by.values() and "admin" in by.values()


def test_there_is_no_websocket_route(app: Any) -> None:
    assert [r.path for r in app.routes if isinstance(r, WebSocketRoute)] == []


def _outside(app: Any) -> set[tuple[str, str]]:
    """Every (method, path) outside /api/v1 that no key guards; a mount is ("MOUNT", path)."""
    found: set[tuple[str, str]] = set()
    for r in app.routes:
        path = getattr(r, "path", "")
        if isinstance(r, APIRoute) and (
            path.startswith("/api/v1") or _dependency_class(r) != "none"
        ):  # a Route or Mount under /api/v1 is not covered by _inventory, so it is listed here
            continue
        found |= {("MOUNT", path)} if isinstance(r, Mount) else {(m, path) for m in r.methods or ()}
    return found


_DOCS = {
    (m, p)
    for p in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc")
    for m in ("GET", "HEAD")
}


@pytest.mark.parametrize("production", [False, True])
def test_keyless_routes_outside_api_v1_are_exactly_the_known_set(
    monkeypatch: pytest.MonkeyPatch, production: bool
) -> None:
    monkeypatch.setenv("PROMETHEUS_ENABLED", "true")
    if production:  # the production posture needs auth on and a key hash (made here, not stored)
        digest = hashlib.sha256(secrets.token_hex(16).encode()).hexdigest()
        for k, v in (
            ("ENVIRONMENT", "production"),
            ("REQUIRE_API_AUTH", "true"),
            ("API_KEY_HASH", digest),
        ):
            monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    from api.main import create_app

    app = create_app()
    expected = {("GET", "/health"), ("GET", "/metrics")} | (set() if production else _DOCS)
    assert _outside(app) == expected  # docs routes exist only outside production
    app.add_api_route("/extra", lambda: {})  # planted offenders: a route and a mount, and in
    app.mount("/static", FastAPI())  # production a docs route
    planted = {("GET", "/extra"), ("MOUNT", "/static")}
    if production:
        app.add_route("/docs", lambda request: None)
        planted |= {("GET", "/docs"), ("HEAD", "/docs")}
    assert _outside(app) - expected == planted
    get_settings.cache_clear()
