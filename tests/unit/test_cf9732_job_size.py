"""CF-97-32 (patch S, on top of K): the per-server size limit for backtest and optimize.

Hermetic (no Postgres, no network, no sleeps).  Part S is the limit itself; part V proves the
safety paths never consult it.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Generator, Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from structlog.testing import capture_logs

from api.config import Settings, get_settings
from api.services import admission, kill_switch, research_size
from api.services.cost_profiles import MAX_BACKTEST_BARS, check_backtest_request_bounds
from common.types import TimeFrame
from tests.integration.test_wp21_cost_api import (  # noqa: F401  (fixtures + HTTP harness)
    _BACKTEST,
    _BARS,
    _C,
    _OPT_BARS,
    _OPT_BODY,
    _clean_run_tasks,
    _hdr,
    app,  # fixture: requested by name in ``c`` below
)
from tests.unit.test_wp17a_round2_security import _make_engine, _make_request, _make_run

_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2024, 1, 1, tzinfo=UTC)
_H = TimeFrame.ONE_HOUR


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
    get_settings.cache_clear()
    admission._reset_for_tests()
    kill_switch.reset_state_for_tests()
    yield
    admission._reset_for_tests()
    kill_switch.reset_state_for_tests()
    get_settings.cache_clear()


@pytest.fixture()
def c(app: Any) -> Generator[_C, None, None]:  # noqa: F811
    client = _C(app)
    yield client
    client.close()


def _limit(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    monkeypatch.setenv("JOB_MAX_BAR_SYMBOLS", str(value))
    get_settings.cache_clear()


# --------------------------------------------------------------------------------------------
# S: the limit
# --------------------------------------------------------------------------------------------
def test_s_default_is_50000_and_the_ceiling_is_the_fixed_one() -> None:
    assert Settings.model_fields["job_max_bar_symbols"].default == 50_000
    assert get_settings().job_max_bar_symbols == 50_000
    assert MAX_BACKTEST_BARS == 500_000
    top = Settings(job_max_bar_symbols=100_000)  # type: ignore[call-arg]
    assert top.job_max_bar_symbols == 100_000  # CF-97-109: the CF-26-84 T2 upper bound


@pytest.mark.parametrize(
    "bad", [0, 100_001, MAX_BACKTEST_BARS, MAX_BACKTEST_BARS + 1, -1, "abc", 1.5, "1e5", ""]
)
def test_s_invalid_values_are_rejected(bad: object) -> None:
    with pytest.raises(ValidationError):
        Settings(job_max_bar_symbols=bad)  # type: ignore[call-arg]


@pytest.mark.parametrize(("hours", "n", "size"), [(24, 1, 24), (24, 3, 72), (0, 4, 0), (1, 2, 2)])
def test_s_size_is_ceil_bars_times_symbols(hours: int, n: int, size: int) -> None:
    assert research_size.bar_symbols(_T0, _T0 + timedelta(hours=hours), _H, n) == size
    assert research_size.bar_symbols(_T0, _T0 + timedelta(hours=1, minutes=1), _H, 1) == 2
    naive = _T0.replace(tzinfo=None)
    assert research_size.bar_symbols(naive, naive + timedelta(hours=5), _H, 1) == 5  # naive = UTC


def test_s_the_size_matches_the_existing_hard_bound_at_its_edge() -> None:
    edge = _T0 + timedelta(hours=100_000)
    assert research_size.bar_symbols(_T0, edge, _H, 5) == MAX_BACKTEST_BARS
    check_backtest_request_bounds(start=_T0, end=edge, timeframe=_H, n_symbols=5)
    over = edge + timedelta(minutes=1)
    assert research_size.bar_symbols(_T0, over, _H, 5) == MAX_BACKTEST_BARS + 5
    with pytest.raises(HTTPException):
        check_backtest_request_bounds(start=_T0, end=over, timeframe=_H, n_symbols=5)


def _check(hours: int = 24, n: int = 1, kind: str = "backtest") -> None:
    asyncio.run(  # check_job_size is async since CF-97-101
        research_size.check_job_size(
            kind=kind, start=_T0, end=_T0 + timedelta(hours=hours), timeframe=_H, n_symbols=n
        )
    )


def test_s_at_the_limit_passes_one_above_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _limit(monkeypatch, 24)
    _check(hours=24)  # exactly the limit
    with pytest.raises(HTTPException) as ei:
        _check(hours=25)
    assert ei.value.status_code == 422
    assert ei.value.detail == {"code": "job_too_large", "max_bar_symbols": 24}
    with pytest.raises(HTTPException):
        _check(hours=13, n=2)  # symbols multiply: 26 > 24


def test_s_the_refusal_is_counted_and_logs_no_request_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limit(monkeypatch, 10)
    rec = MagicMock()
    monkeypatch.setattr(research_size, "metrics", rec)
    with capture_logs() as logs, pytest.raises(HTTPException):
        _check(hours=11, kind="optimize")
    rec.increment.assert_called_once_with(
        "research_refused_total", labels={"code": "job_too_large", "kind": "optimize"}
    )
    assert [e["event"] for e in logs] == ["research.job_too_large"]
    assert set(logs[0]) == {"event", "kind", "size", "limit", "log_level"}


def test_s_http_backtest_and_optimize_refuse_above_the_limit_before_any_fetch(
    c: _C, monkeypatch: pytest.MonkeyPatch
) -> None:
    _limit(monkeypatch, 119)  # the harness backtest window is 120 bars, the optimize one 301
    with (
        patch("api.routers.runs._fetch_bars_for_backtest", side_effect=AssertionError("fetch")),
        patch(
            "api.routers.optimize._fetch_bars_for_backtest",
            new=AsyncMock(side_effect=AssertionError("fetch")),
        ),
    ):
        bt = c.client.post("/api/v1/runs", json=_BACKTEST, headers=_hdr())
        opt = c.client.post("/api/v1/optimize", json=_OPT_BODY)
    for resp in (bt, opt):
        assert resp.status_code == 422
        assert resp.json()["detail"] == {"code": "job_too_large", "max_bar_symbols": 119}
    assert c.store._rows == {}  # refused before the idempotency claim
    c.db.add.assert_not_called()
    assert admission._held is None


def test_s_http_at_the_limit_both_run(c: _C, monkeypatch: pytest.MonkeyPatch) -> None:
    _limit(monkeypatch, 301)
    with patch("api.routers.runs._fetch_bars_for_backtest", return_value=_BARS):
        assert c.client.post("/api/v1/runs", json=_BACKTEST, headers=_hdr()).status_code == 201
    with patch(
        "api.routers.optimize._fetch_bars_for_backtest", new=AsyncMock(return_value=_OPT_BARS)
    ):
        resp = c.client.post("/api/v1/optimize", json=_OPT_BODY)
    assert resp.status_code == 200, resp.text


def test_s_the_existing_bound_codes_keep_priority(c: _C, monkeypatch: pytest.MonkeyPatch) -> None:
    _limit(monkeypatch, 1)  # everything is "too large" for the new limit
    many = [f"S{i}/USD" for i in range(21)]
    with patch("api.routers.optimize._fetch_bars_for_backtest", side_effect=AssertionError):
        resp = c.client.post("/api/v1/optimize", json={**_OPT_BODY, "symbols": many})
    assert resp.json()["detail"] == {"code": "too_many_symbols"}


# --------------------------------------------------------------------------------------------
# V: the safety paths never consult the limit
# --------------------------------------------------------------------------------------------
async def test_v_stop_and_emergency_stop_work_with_the_limit_tiny_and_exploding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.routers.runs import emergency_stop_run, stop_run

    _limit(monkeypatch, 1)
    boom = MagicMock(side_effect=AssertionError("a safety path consulted the size limit"))
    monkeypatch.setattr(research_size, "check_job_size", boom)
    run = _make_run(run_mode="live", status="running")
    db = AsyncMock()
    found = MagicMock()
    found.scalar_one_or_none.return_value = run
    db.execute = AsyncMock(return_value=found)
    db.flush = AsyncMock()
    engine = _make_engine(symbols=["BTC/EUR"], held={"BTC/EUR": Decimal("0.01")})
    with (
        patch("api.routers.runs._RUN_ENGINES", {str(run.id): engine}),
        patch("api.routers.runs._RUN_TASKS", {}),
        patch("api.routers.runs._LEARNING_INSTANCES", {}),
        patch("api.services.audit_log.record_audit_event", new=AsyncMock()),
    ):
        await stop_run(run.id, db, _make_request(), flatten=False)
        assert run.status == "stopped"
        run2 = _make_run(run_mode="live", status="orphaned")
        found.scalar_one_or_none.return_value = run2
        out = await emergency_stop_run(
            run2.id, _make_request(), db, reason="incident", flatten=False
        )
        assert out.exposure_unknown is True
    boom.assert_not_called()


def test_v_the_limit_is_named_only_by_the_two_research_entry_points() -> None:
    gate = ("check_job_size", "research_size", "job_max_bar_symbols")
    named = {
        p.relative_to(_ROOT).as_posix()
        for p in (_ROOT / "apps").rglob("*.py")
        if any(g in p.read_text() for g in gate)
    }
    assert named == {
        "apps/api/config.py",
        "apps/api/main.py",  # CF-97-101: the startup line
        "apps/api/routers/optimize.py",
        "apps/api/routers/runs.py",
        "apps/api/services/live_presence.py",  # CF-97-101: docstring only (one-way import note)
        "apps/api/services/research_size.py",
    }
    for rel in ("apps/api/routers/runs.py", "apps/api/routers/optimize.py"):
        assert (_ROOT / rel).read_text().count("check_job_size(") == 1, rel
    src = (_ROOT / "apps/api/routers/runs.py").read_text()
    safety = {"stop_run", "emergency_stop_run"}
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.AsyncFunctionDef | ast.FunctionDef) and node.name in safety:
            text = ast.get_source_segment(src, node) or ""
            assert not any(g in text for g in gate), node.name
