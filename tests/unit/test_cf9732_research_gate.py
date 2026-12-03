"""CF-97-32 (patch K): no new research while the kill switch is on.

Hermetic (no Postgres, no network, no sleeps).  Part K is the gate in ``admission.try_acquire``
and the auto-retrain skip; part V proves the safety paths (stop, emergency-stop, kill switch)
never consult it.
"""

from __future__ import annotations

import ast
import asyncio
import uuid
from collections.abc import Generator, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException
from structlog.testing import capture_logs

import api.routers.ml as ml_module
import api.routers.runs as runs_module
from api.config import get_settings
from api.schemas import RunDetailResponse
from api.services import admission, kill_switch
from tests.integration.test_wp21_cost_api import (  # noqa: F401  (fixtures + HTTP harness)
    _BACKTEST,
    _BARS,
    _C,
    _OPT_BODY,
    _clean_run_tasks,
    _hdr,
    app,  # fixture: requested by name in ``c`` below
)
from tests.unit.test_cf9703_admission import _service
from tests.unit.test_wp17a_round2_security import _make_engine, _make_request, _make_run

_ROOT = Path(__file__).resolve().parents[2]
_KINDS: tuple[admission.Kind, ...] = ("backtest", "optimize", "ml_train", "ml_retrain")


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


# --------------------------------------------------------------------------------------------
# K: the gate
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", _KINDS)
async def test_k_every_kind_is_refused_with_409_and_takes_no_slot(kind: admission.Kind) -> None:
    kill_switch.latch_in_memory("test")
    with pytest.raises(admission.KillSwitchRefused) as ei:
        admission.try_acquire(kind)
    assert ei.value.status_code == 409
    assert ei.value.detail == {"code": "kill_switch_active"}
    assert not ei.value.headers  # not a "retry in 30 s" case
    assert admission._held is None


async def test_k_not_latched_still_acquires_and_releases() -> None:
    lease = admission.try_acquire("backtest")
    assert admission._held is lease
    lease.release()
    assert admission._held is None


async def test_k_unknown_latch_state_is_fail_closed() -> None:
    kill_switch.mark_unknown()
    with pytest.raises(admission.KillSwitchRefused):
        admission.try_acquire("optimize")


async def test_k_a_running_job_is_not_touched_and_clearing_reopens() -> None:
    lease = admission.try_acquire("backtest")
    kill_switch.latch_in_memory("test")
    assert lease.open and admission._held is lease  # the conservative option: let it finish
    with pytest.raises(admission.KillSwitchRefused):  # 409 wins over the busy 429
        admission.try_acquire("optimize")
    lease.release()
    assert admission._held is None
    kill_switch.reset_state_for_tests()
    admission.try_acquire("optimize").release()


async def test_k_busy_without_kill_switch_stays_429() -> None:
    lease = admission.try_acquire("backtest")
    with pytest.raises(admission.AdmissionRefused) as ei:
        admission.try_acquire("ml_train")
    assert ei.value.status_code == 429 and not isinstance(ei.value, admission.KillSwitchRefused)
    lease.release()


async def test_k_the_refusal_is_counted_and_logged_with_closed_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rec = MagicMock()
    monkeypatch.setattr(admission, "metrics", rec)
    kill_switch.latch_in_memory("test")
    with capture_logs() as logs, pytest.raises(admission.KillSwitchRefused):
        admission.try_acquire("ml_retrain")
    rec.increment.assert_called_once_with(
        "admission_refused_total", labels={"code": "kill_switch_active", "kind": "ml_retrain"}
    )
    events = [e for e in logs if e["event"] == "admission.refused_kill_switch"]
    assert events == [
        {"event": "admission.refused_kill_switch", "kind": "ml_retrain", "log_level": "warning"}
    ]


def test_k_the_gate_is_a_subclass_so_every_existing_except_site_handles_it() -> None:
    assert issubclass(admission.KillSwitchRefused, admission.AdmissionRefused)
    assert issubclass(admission.KillSwitchRefused, HTTPException)


def test_k_the_gate_is_the_first_statement_of_try_acquire() -> None:
    tree = ast.parse((_ROOT / "apps/api/services/admission.py").read_text())
    fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "try_acquire"
    )
    statements = [ast.unparse(s) for s in fn.body if not isinstance(s, ast.Global)]
    assert statements[1] == "_refuse_if_kill_switch(kind)"  # [0] is the docstring
    assert statements[2].startswith("if _held is not None")  # before the slot test
    assert not any(isinstance(n, ast.Await) for n in ast.walk(fn))  # still synchronous


def test_k_http_backtest_optimize_train_and_retrain_are_refused(
    c: _C, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = AsyncMock(side_effect=AssertionError("must not fetch while the kill switch is on"))
    service = MagicMock()
    monkeypatch.setattr(ml_module, "_retraining_service", service)
    kill_switch.latch_in_memory("test")
    with (
        patch("api.routers.runs._fetch_bars_for_backtest", new=fetched),
        patch("api.routers.optimize._fetch_bars_for_backtest", new=fetched),
    ):
        replies = [
            c.client.post("/api/v1/runs", json=_BACKTEST, headers=_hdr()),
            c.client.post("/api/v1/optimize", json=_OPT_BODY),
            c.client.post("/api/v1/ml/train?symbol=BTC/USDT"),
            c.client.post("/api/v1/ml/retrain/BTC/USDT"),
        ]
    assert [r.status_code for r in replies] == [409, 409, 409, 409]
    assert all(r.json() == {"detail": {"code": "kill_switch_active"}} for r in replies)
    c.db.add.assert_not_called()
    service.manual_retrain.assert_not_called()
    assert admission._held is None


def test_k_http_a_refused_claim_is_reclaimed_and_a_replay_returns_before_the_gate(
    c: _C, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = _hdr()
    claim = uuid.UUID(key["Idempotency-Key"])
    kill_switch.latch_in_memory("test")
    with patch("api.routers.runs._fetch_bars_for_backtest", return_value=_BARS):
        refused = c.client.post("/api/v1/runs", json=_BACKTEST, headers=key)
        assert refused.status_code == 409
        row = c.store.row(claim)
        assert row is not None and row.status == "failed"  # the claim was marked failed
        kill_switch.reset_state_for_tests()
        first = c.client.post("/api/v1/runs", json=_BACKTEST, headers=key)  # same key, reclaimed
        assert first.status_code == 201, first.text
        row = c.store.row(claim)
        assert row is not None and row.status == "completed"
        c.store.mark_run_exists(row.run_id)  # type: ignore[arg-type]
        stored = MagicMock(scalar_one_or_none=MagicMock(return_value=MagicMock()))
        c.db.execute = AsyncMock(return_value=stored)
        stored_body = RunDetailResponse.model_validate(first.json())
        monkeypatch.setattr(runs_module, "_run_orm_to_detail_response", lambda _run: stored_body)
        kill_switch.latch_in_memory("test")
        replay = c.client.post("/api/v1/runs", json=_BACKTEST, headers=key)  # completed: replay
    assert replay.status_code == 201 and replay.json() == first.json()  # before the gate


# --------------------------------------------------------------------------------------------
# K: the auto-retrain loop
# --------------------------------------------------------------------------------------------
def _events(logs: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [e for e in logs if e["event"] == name]


async def _poll(monkeypatch: pytest.MonkeyPatch) -> tuple[list[dict[str, Any]], list[Any]]:
    svc, ran = _service(), []

    async def job(**kw: Any) -> None:
        ran.append(kw)

    monkeypatch.setattr(svc, "_do_retrain", job)
    with capture_logs() as logs:
        await asyncio.wait_for(svc._check_and_retrain("BTC/USDT", "1h"), 5)
    return logs, ran


async def test_k_retrain_poll_with_the_switch_on_skips_with_its_own_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kill_switch.latch_in_memory("test")
    logs, ran = await _poll(monkeypatch)
    assert not ran and admission._held is None  # no job, no model write, no slot
    (event,) = _events(logs, "admission.skipped_kill_switch")
    assert event == {
        "event": "admission.skipped_kill_switch",
        "component": "retraining_service",
        "kind": "ml_retrain",
        "code": "kill_switch_active",
        "log_level": "info",
    }
    assert not _events(logs, "admission.skipped_busy")


async def test_k_retrain_poll_with_the_switch_clear_and_the_slot_busy_still_says_busy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    busy = admission.try_acquire("backtest")
    logs, ran = await _poll(monkeypatch)
    assert not ran and admission._held is busy
    (event,) = _events(logs, "admission.skipped_busy")
    assert event["symbol"] == "BTC/USDT" and event["timeframe"] == "1h"
    assert not _events(logs, "admission.skipped_kill_switch")


async def test_k_retrain_poll_switch_on_and_slot_busy_reports_the_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    busy = admission.try_acquire("backtest")
    kill_switch.latch_in_memory("test")
    logs, ran = await _poll(monkeypatch)
    assert not ran and admission._held is busy
    assert len(_events(logs, "admission.skipped_kill_switch")) == 1
    assert not _events(logs, "admission.skipped_busy")


# --------------------------------------------------------------------------------------------
# V: the safety paths never consult the gate
# --------------------------------------------------------------------------------------------
async def test_v_stop_and_emergency_stop_work_with_the_gate_closed_and_exploding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.routers.runs import emergency_stop_run, stop_run

    held = admission.try_acquire("backtest")  # the single slot is taken
    kill_switch.latch_in_memory("test")  # and the kill switch is on
    boom = MagicMock(side_effect=AssertionError("a safety path consulted the research gate"))
    monkeypatch.setattr(admission, "try_acquire", boom)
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
        response = await stop_run(run.id, db, _make_request(), flatten=False)
        assert run.status == "stopped" and response.unprotected_positions
        run2 = _make_run(run_mode="live", status="orphaned")
        found.scalar_one_or_none.return_value = run2
        out = await emergency_stop_run(
            run2.id, _make_request(), db, reason="incident", flatten=False
        )
        assert out.exposure_unknown is True
    boom.assert_not_called()
    held.release()


def test_v_kill_switch_status_answers_while_the_slot_is_held_and_the_switch_is_on(c: _C) -> None:
    kill_switch.latch_in_memory("test")
    resp = c.client.get("/api/v1/emergency/kill-switch")
    assert resp.status_code == 200 and resp.json()["latched"] is True


def _function_sources(rel: str, names: set[str]) -> dict[str, str]:
    src = (_ROOT / rel).read_text()
    out = {
        n.name: ast.get_source_segment(src, n) or ""
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.AsyncFunctionDef | ast.FunctionDef) and n.name in names
    }
    assert set(out) == names, rel
    return out


def test_v_no_safety_handler_names_the_gate() -> None:
    sources = _function_sources("apps/api/routers/runs.py", {"stop_run", "emergency_stop_run"})
    sources |= _function_sources(
        "apps/api/routers/emergency.py", {"kill_switch", "kill_switch_clear", "kill_switch_status"}
    )
    for name, text in sources.items():
        for gate in ("admission", "try_acquire", "KillSwitchRefused"):
            assert gate not in text, (name, gate)


def test_v_the_gate_is_named_only_in_admission_and_the_retrain_loop() -> None:
    named = {
        p.relative_to(_ROOT).as_posix()
        for p in (_ROOT / "apps").rglob("*.py")
        if "KillSwitchRefused" in p.read_text() or "_refuse_if_kill_switch" in p.read_text()
    }
    assert named == {"apps/api/services/admission.py", "apps/api/services/retraining.py"}
