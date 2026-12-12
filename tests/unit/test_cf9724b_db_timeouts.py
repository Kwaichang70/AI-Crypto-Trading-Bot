"""CF-97-24(4)(b): transaction-local DB time limits for research and maintenance writes.

Unit level only (no database).  What needs Postgres (set_config binding under asyncpg, the 57014 and
55P03 timings, the pooled-connection SHOW checks) is on the scratch-cluster evidence list.
"""

from __future__ import annotations

import ast
import asyncio
import re
import secrets
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from fastapi import HTTPException
from pydantic import ValidationError

from api.config import Settings
from api.db import research_tx as rt

ROOT = Path(__file__).resolve().parents[2]
_VARS = {
    "DB_RESEARCH_STATEMENT_TIMEOUT_S": "db_research_statement_timeout_s",
    "DB_RESEARCH_LOCK_TIMEOUT_S": "db_research_lock_timeout_s",
    "DB_APPLICATION_NAME": "db_application_name",
}


def _src(rel: str) -> str:
    return (ROOT / rel).read_text()


class _Err(Exception):
    def __init__(self, sqlstate: str | None, msg: str = "boom") -> None:
        super().__init__(msg)
        self.sqlstate = sqlstate


class _Rec:
    """Stands in for the metrics registry and the logger."""

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def increment(self, name: str, **kw: Any) -> None:
        self.calls.append((name, kw))

    def warning(self, event: str, **kw: Any) -> None:
        self.calls.append((event, kw))


class _Session:
    def __init__(self) -> None:
        self.executed: list[tuple[Any, Any]] = []

    async def execute(self, stmt: Any, params: Any = None) -> None:
        self.executed.append((stmt, params))


@pytest.fixture()
def rec(monkeypatch: pytest.MonkeyPatch) -> _Rec:
    r = _Rec()
    monkeypatch.setattr(rt, "metrics", r)
    monkeypatch.setattr(rt, "_log", r)
    return r


def test_helper_sql_is_constant_transaction_local_and_bound() -> None:
    sql = str(rt._SET)
    assert "set_config('statement_timeout', :s, true)" in sql
    assert "set_config('lock_timeout', :l, true)" in sql
    assert sql.count("true") == 2 and "false" not in sql.lower()
    s = _Session()
    asyncio.run(rt.apply_timeouts(s))  # type: ignore[arg-type]
    assert s.executed == [(rt._SET, {"s": "15s", "l": "5s"})]


def test_helper_binds_the_configured_values(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = SimpleNamespace(db_research_statement_timeout_s=40, db_research_lock_timeout_s=9)
    monkeypatch.setattr(rt, "get_settings", lambda: cfg)
    s = _Session()
    asyncio.run(rt.apply_timeouts(s))  # type: ignore[arg-type]
    assert s.executed[0][1] == {"s": "40s", "l": "9s"}


@pytest.mark.parametrize("kind", ["backtest", "optimize"])
@pytest.mark.parametrize("state", ["57014", "55P03", "25P03"])
def test_request_kinds_map_to_the_exact_503_and_count_closed_labels(
    rec: _Rec, kind: str, state: str
) -> None:
    http = rt.classify_timeout(_Err(state), kind)  # type: ignore[arg-type]
    assert isinstance(http, HTTPException) and http.status_code == 503
    assert http.detail == {"code": "db_timeout"} and http.headers == {"Retry-After": "5"}
    assert rec.calls == [
        ("db_timeout_total", {"labels": {"code": state, "kind": kind}}),
        ("db.timeout", {"kind": kind, "code": state}),
    ]


@pytest.mark.parametrize("kind", ["idempotency_prune", "retention"])
def test_maintenance_kinds_count_and_reraise_the_original(rec: _Rec, kind: str) -> None:
    err = _Err("57014")
    assert rt.classify_timeout(err, kind) is None  # type: ignore[arg-type]
    assert rec.calls[0] == ("db_timeout_total", {"labels": {"code": "57014", "kind": kind}})

    async def run() -> None:
        async with rt.research_tx(_Session(), kind):  # type: ignore[arg-type]
            raise err

    with pytest.raises(_Err) as ei:
        asyncio.run(run())
    assert ei.value is err


def test_other_errors_are_neither_counted_nor_mapped(rec: _Rec) -> None:
    for e in (_Err("23505"), _Err(None), ValueError("x"), HTTPException(500)):
        assert rt.classify_timeout(e, "backtest") is None
    assert rec.calls == []


def test_the_cause_chain_walk_is_needed_for_the_t1_inner_handler(rec: _Rec) -> None:
    # What create_run does: the statement timed out, the inner ``except Exception`` flushes on the
    # aborted transaction (a second error whose __context__ is the timeout) and raises a 500
    # ``from`` it.  Only the chain walk still finds the SQLSTATE.
    try:
        try:
            raise _Err("57014")
        except _Err:
            try:
                raise RuntimeError("flush on an aborted transaction")
            except RuntimeError as second:
                raise HTTPException(500, "Backtest execution failed.") from second
    except HTTPException as outer:
        assert outer.__cause__ is not None and not hasattr(outer, "sqlstate")
        http = rt.classify_timeout(outer, "backtest")
    assert http is not None and http.detail == {"code": "db_timeout"}
    loop = RuntimeError("loop")
    loop.__cause__ = loop
    assert rt.classify_timeout(loop, "backtest") is None  # bounded walk, no hang


def test_error_text_never_reaches_the_response_the_log_or_the_labels(rec: _Rec) -> None:
    canary = secrets.token_hex(16)
    http = rt.classify_timeout(_Err("55P03", f"key {canary}"), "optimize")  # type: ignore[arg-type]
    assert http is not None
    assert canary not in repr((http.detail, http.headers, rec.calls))


def test_the_context_manager_applies_the_limits_before_the_body() -> None:
    s = _Session()

    async def run() -> None:
        async with rt.research_tx(s, "retention"):  # type: ignore[arg-type]
            assert len(s.executed) == 1

    asyncio.run(run())


@pytest.mark.parametrize(
    "bad",
    [
        {"db_research_statement_timeout_s": 4, "db_research_lock_timeout_s": 1},
        {"db_research_statement_timeout_s": 601},
        {"db_research_lock_timeout_s": 0},
        {"db_research_lock_timeout_s": 61},
        {"db_research_statement_timeout_s": 600, "db_research_lock_timeout_s": 61},
        {"db_research_statement_timeout_s": 5},  # lock default 5 is not below 5
        {"db_research_lock_timeout_s": 15},
        {"db_application_name": "bad name"},
        {"db_application_name": ""},
        {"db_application_name": "a" * 49},
        {"db_application_name": "x\n"},
    ],
)
def test_settings_reject_bad_bounds_and_names(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **bad)


def test_settings_defaults_and_the_longest_alembic_name_fit_postgres() -> None:
    s = Settings(_env_file=None, db_application_name="a" * 48)
    assert (s.db_research_statement_timeout_s, s.db_research_lock_timeout_s) == (15, 5)
    assert len(f"{s.db_application_name}-migrate") == 56 <= 63


def test_the_engine_and_alembic_carry_the_application_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.db import session

    seen: dict[str, Any] = {}
    cfg = Settings(_env_file=None, db_application_name="probe")
    monkeypatch.setattr(session, "get_settings", lambda: cfg)
    monkeypatch.setattr(session, "create_engine_from_url", lambda *a, **k: seen.update(k))
    session._build_engine()
    assert seen["connect_args"] == {"server_settings": {"application_name": "probe"}}
    env = _src("infra/alembic/env.py")
    assert 'app_name = f"{name}-migrate"' in env  # R-9724b-10: the Settings fallback is kept
    assert "try:\n        name = get_settings().db_application_name\n    except Exception:" in env
    assert 'name = Settings.model_fields["db_application_name"].default' in env
    assert 'connect_args={"server_settings": {"application_name": app_name}}' in env


def test_compose_forwards_the_three_names_with_the_settings_defaults() -> None:
    text = _src("infra/docker-compose.yml")
    env = yaml.safe_load(text)["services"]["api"]["environment"]
    for var, field in _VARS.items():
        default = Settings.model_fields[field].default
        assert env[var] == f"${{{var}:-{default}}}"
        assert len(re.findall(rf"^\s*{var}:", text, re.M)) == 1
    assert [15, 5, "ai-crypto-bot-api"] == [
        Settings.model_fields[f].default for f in _VARS.values()
    ]
    assert "DB_TAIL_TERMINATE_ENABLED" not in text.upper()
    assert not [f for f in Settings.model_fields if "tail_terminate" in f]


def _py_files() -> list[Path]:
    return [p for r in ("apps", "packages") for p in (ROOT / r).rglob("*.py")]


_NAMES = {"research_tx", "apply_timeouts", "classify_timeout"}


def _uses_helper(src: str) -> bool:
    """Any import form (from, import, import as, relative, importlib string) or attribute use."""
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.ImportFrom) and (
            (n.module or "").endswith("research_tx")
            or any(a.name == "research_tx" for a in n.names)
        ):
            return True
        if isinstance(n, ast.Import) and any(a.name.endswith("research_tx") for a in n.names):
            return True
        if isinstance(n, ast.Constant) and n.value == "api.db.research_tx":
            return True
        if isinstance(n, ast.Attribute) and n.attr in _NAMES:
            return True
    return False


@pytest.mark.parametrize(
    "src",
    [
        "from api.db.research_tx import apply_timeouts",
        "from api.db import research_tx as r",
        "from . import research_tx",
        "import api.db.research_tx as m",
        "import importlib\nimportlib.import_module('api.db.research_tx')",
        "def f(m):\n    return m.classify_timeout(1, 'x')",
    ],
)
def test_the_scope_detector_catches_every_import_and_call_form(src: str) -> None:
    assert _uses_helper(src)
    assert not _uses_helper("import os\nfrom api.db import session")


def test_only_the_four_research_sites_use_the_helper_and_no_one_else_sets_limits() -> None:
    users = {
        p.relative_to(ROOT).as_posix()
        for p in _py_files()
        if p.name != "research_tx.py" and _uses_helper(p.read_text())
    }
    assert users == {
        "apps/api/routers/runs.py",
        "apps/api/routers/optimize.py",
        "apps/api/services/idempotency.py",
        "apps/api/services/retention.py",
        "apps/api/services/research_size.py",  # CF-97-101: the live-state read (2 s / 1 s)
    }
    for p in _py_files():
        t = p.read_text()
        if p.name != "research_tx.py":
            assert "set_config(" not in t, p
        assert "idle_in_transaction_session_timeout" not in t, p  # CF-97-21 / CF-97-42


_NON_LOCAL = re.compile(
    r"\bSET\s+(?:SESSION\s+)?(?:statement_timeout|lock_timeout)\b|set_config\([^)]*,\s*false\s*\)",
    re.I,
)


def test_no_session_level_limit_exists_anywhere_and_the_detector_sees_it() -> None:
    assert _NON_LOCAL.search("SET statement_timeout = '5s'")
    assert _NON_LOCAL.search("set_config('lock_timeout', :l, false)")
    assert not _NON_LOCAL.search("SET LOCAL lock_timeout = '2s'")
    for r in ("apps", "packages", "infra"):
        for p in (ROOT / r).rglob("*"):
            if p.suffix in {".py", ".sql", ".sh", ".yml", ".yaml", ".ini"} and p.is_file():
                assert not _NON_LOCAL.search(p.read_text(errors="ignore")), p


def _calls(rel: str, name: str) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(ast.parse(_src(rel)))
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None)) == name
    ]


def test_each_site_uses_the_helper_exactly_once_with_its_own_kind() -> None:
    for rel, fn, kind in (
        ("apps/api/routers/runs.py", "classify_timeout", "backtest"),
        ("apps/api/routers/optimize.py", "classify_timeout", "optimize"),
        ("apps/api/services/idempotency.py", "research_tx", "idempotency_prune"),
        ("apps/api/services/retention.py", "research_tx", "retention"),
    ):
        (call,) = _calls(rel, fn)
        assert ast.literal_eval(call.args[-1]) == kind
    for rel in ("apps/api/routers/runs.py", "apps/api/routers/optimize.py"):
        assert len(_calls(rel, "apply_timeouts")) == 1
    src = _src("apps/api/routers/runs.py")
    assert "if is_backtest:\n            await apply_timeouts(db)\n        db.add(run_orm)" in src
    opt = _src("apps/api/routers/optimize.py")
    assert "await apply_timeouts(db)\n        db.add(orm_run)" in opt
    assert 'if is_backtest and (http := classify_timeout(exc, "backtest")) is not None:' in src


def test_a_suppressed_context_is_not_walked_and_a_cancellation_is_never_replaced(
    rec: _Rec,
) -> None:
    class StoreUnavailable(Exception):
        pass

    try:
        try:
            raise _Err("57014")
        except _Err:
            raise StoreUnavailable("ohlcv_store_unavailable") from None
    except StoreUnavailable as e:
        assert rt.classify_timeout(e, "backtest") is None  # DB-9724b-01: passes through unchanged
    for exc in (asyncio.CancelledError(), KeyboardInterrupt()):
        exc.__cause__ = _Err("55P03")
        assert rt.classify_timeout(exc, "backtest") is None  # DB-9724b-02
    assert rec.calls == []


@pytest.mark.parametrize("state", ["57014", "55P03"])
def test_a_real_dbapi_error_carries_the_sqlstate_on_orig(rec: _Rec, state: str) -> None:
    from sqlalchemy.exc import DBAPIError

    try:
        try:
            raise _Err(state)
        except _Err as orig:
            raise DBAPIError("SELECT 1", {}, orig) from orig
    except DBAPIError as e:
        assert not hasattr(e, "sqlstate")
        http = rt.classify_timeout(e, "optimize")
    assert http is not None and http.status_code == 503
    bare = DBAPIError("SELECT 1", {}, _Err(state))  # no __cause__: only the .orig hop finds it
    assert rt.classify_timeout(bare, "optimize") is not None
