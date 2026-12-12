"""CF-97-90 part 1 (D-115, D-118, D-136): the keyless surface the runbooks name is the app's own.

The sentence in the operator briefing and in api-key-auth-switch.md Part 2 section 6 is rebuilt
from the production app (the route inventory of test_cf9737_route_inventory.py), so a new keyless
route, or re-opening signals, fails this pin until the documents say so.
"""

from __future__ import annotations

import hashlib
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi import Depends

from api.config import get_settings
from api.deps import require_admin
from tests.unit.test_cf9737_route_inventory import _inventory, _outside

_ROOT = Path(__file__).resolve().parents[2]
_RUNBOOKS = _ROOT / "docs" / "runbooks"
_NO_ROUTE = "A path that matches no route answers 404."
_KILL = "the two kill-switch routes need it instead of `X-API-Key`"
_BOTH = "resume and entries-latch/clear need both"
_PLANTED = (
    ("except `/api/v1/metrics`", "except `/api/v1/metrics` and `/api/v1/signals/current`"),
    ("except `/api/v1/metrics` (also answered 404 by Caddy); ", ""),
    ("needs the key (401 without it)", "needs the key (403 without it)"),
    ("(401 without it, 403 with a wrong one)", "(403 without it, 403 with a wrong one)"),
    (_NO_ROUTE, "A path that matches no route answers 401."),
    (_KILL, _KILL.replace("instead of", "in addition to")),
    (_BOTH, _BOTH.replace("both", "it instead")),
    (f" {_KILL}; {_BOTH}.", ""),
    (
        f"{_KILL}; {_BOTH}",
        _BOTH.replace("both", "it instead of `X-API-Key`")
        + "; "
        + _KILL.replace("instead of `X-API-Key`", "both"),
    ),
)


@pytest.fixture()
def production_app(monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    digest = hashlib.sha256(secrets.token_hex(16).encode()).hexdigest()
    for k, v in (
        ("PROMETHEUS_ENABLED", "true"),
        ("ENVIRONMENT", "production"),
        ("REQUIRE_API_AUTH", "true"),
        ("API_KEY_HASH", digest),
        ("DATABASE_URL", "postgresql+asyncpg://x:x@localhost:5432/x"),
    ):
        monkeypatch.setenv(k, v)
    get_settings.cache_clear()
    from api.main import create_app

    yield create_app()
    get_settings.cache_clear()


def _sentence(app: Any) -> str:
    names = lambda ps: " and ".join(f"`{p}`" for p in sorted(ps))  # noqa: E731
    under = {r["path"] for r in _inventory(app) if r["dependency"] == "none"}
    return (
        "Every `/api/v1/*` request needs the key (401 without it), except "
        f"{names(under)} (also answered 404 by Caddy); {names({p for _, p in _outside(app)})} "
        "stay open."
    )


def _admin_sentence(app: Any) -> str:
    rows = _inventory(app)
    admin = {(r["method"], r["path"]) for r in rows if r["dependency"] == "admin"}
    both = [r["path"].split("/{run_id}/")[1] for r in rows if r["dependency"] == "key+admin"]
    kill = {("POST", "/api/v1/emergency/kill-switch" + tail) for tail in ("", "/clear")}
    return (
        "The admin routes need `X-Admin-Key` (401 without it, 403 with a wrong one): "
        f"{'the two kill-switch routes' if admin == kill else sorted(admin)} need it instead of "
        f"`X-API-Key`; {' and '.join(sorted(both, reverse=True))} need both."
    )


def _texts() -> dict[str, str]:
    switch = (_RUNBOOKS / "api-key-auth-switch.md").read_text("utf-8")
    part2 = switch[switch.index("## 6. What R4 changes") : switch.index("## 7. Preconditions")]
    brief = (_RUNBOOKS / "release-r3-r4-operator-briefing.md").read_text("utf-8")
    return {"briefing": brief, "switch section 6": part2}


def _problems(app: Any, texts: dict[str, str]) -> list[str]:
    want = _sentence(app)
    flat = {k: " ".join(v.split()) for k, v in texts.items()}
    out = [
        f"{k}: the keyless sentence differs from the app" for k, v in flat.items() if want not in v
    ]
    out += [
        f"{k}: missing {p}"
        for k, v in flat.items()
        for p in (_admin_sentence(app), _NO_ROUTE)
        if p not in v
    ]
    caddy = (_ROOT / "infra" / "Caddyfile").read_text("utf-8")
    return out + (
        [] if "handle /api/v1/metrics* {" in caddy else ["Caddy no longer blocks metrics"]
    )


def test_the_documents_name_exactly_the_keyless_paths_of_the_app(production_app: Any) -> None:
    assert "/api/v1/signals/current" not in _sentence(production_app)
    assert _problems(production_app, _texts()) == []


@pytest.mark.parametrize(("old", "new"), _PLANTED)
@pytest.mark.parametrize("doc", ["briefing", "switch section 6"])
def test_planted_offenders_are_found(production_app: Any, doc: str, old: str, new: str) -> None:
    texts = _texts()
    assert old in texts[doc], old
    texts[doc] = texts[doc].replace(old, new, 1)
    assert _problems(production_app, texts) != []


def test_a_new_keyless_route_fails_the_pin(production_app: Any) -> None:
    production_app.add_api_route("/api/v1/zz-keyless", lambda: {})
    assert _problems(production_app, _texts()) != []


def test_a_third_admin_only_route_fails_the_pin(production_app: Any) -> None:
    production_app.add_api_route(
        "/api/v1/zz-admin", lambda: {}, dependencies=[Depends(require_admin)]
    )
    assert _problems(production_app, _texts()) != []
