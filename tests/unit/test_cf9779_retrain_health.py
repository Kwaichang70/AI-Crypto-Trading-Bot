"""CF-97-79: retraining health fields and one poll of grace after a kill-switch clear.

Hermetic (no Postgres, no network, no sleeps): the poll loop runs with a zero interval and a
scripted pair lookup that flips the in-memory latch between polls.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, get_args
from unittest.mock import MagicMock

import pytest
from structlog.testing import capture_logs

import api.services.retraining as retraining_module
from api.config import get_settings
from api.routers.health import RetrainSkipReason
from api.services import admission, kill_switch
from api.services.retraining import SKIP_REASONS, RetrainingService
from tests.unit.test_cf9703_admission import _service
from tests.unit.test_health_background import _make_app

_ROOT = Path(__file__).resolve().parents[2]
_T1, _T2 = datetime(2026, 1, 1, tzinfo=UTC), datetime(2026, 2, 1, tzinfo=UTC)
_PAIRS = [("BTC/USDT", "1h"), ("ETH/USDT", "1h")]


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


def _with_job(monkeypatch: pytest.MonkeyPatch) -> tuple[RetrainingService, list[dict[str, Any]]]:
    svc, ran = _service(), []

    async def job(**kw: Any) -> None:
        ran.append(kw)

    monkeypatch.setattr(svc, "_do_retrain", job)
    return svc, ran


async def _drive(
    monkeypatch: pytest.MonkeyPatch,
    steps: list[str],
    after: Callable[[int], None] | None = None,
) -> tuple[list[tuple[int, str | None, bool]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the real poll loop for ``len(steps)`` polls; ``steps`` sets the latch before each poll.

    Returns, per poll, ``(retrains started so far, last_skip_reason, slot free)`` seen when the poll
    begins (so it describes the previous poll), then the jobs started and the captured logs.
    """
    svc, ran = _with_job(monkeypatch)
    svc._check_interval_seconds = 0  # the loop still yields, it just never waits
    seen: list[tuple[int, str | None, bool]] = []
    inner, calls = svc._check_and_retrain, [0]

    async def check(symbol: str, timeframe: str) -> None:
        await inner(symbol, timeframe)
        calls[0] += 1
        if after is not None:
            after(calls[0])  # runs between two pair checks: the latch or the slot may change here

    monkeypatch.setattr(svc, "_check_and_retrain", check)

    async def pairs() -> list[tuple[str, str]]:
        seen.append((len(ran), svc.last_skip_reason, admission._held is None))
        if len(seen) > len(steps):
            raise asyncio.CancelledError  # ends the loop task
        if steps[len(seen) - 1] == "latch":
            kill_switch.latch_in_memory("test")
        else:
            kill_switch.reset_state_for_tests()
        return _PAIRS

    monkeypatch.setattr(svc, "_get_active_symbol_timeframe_pairs", pairs)
    with capture_logs() as logs:
        await svc.start()
        assert svc._task is not None
        await asyncio.wait({svc._task}, timeout=10)  # a hang guard only
    return seen, ran, logs


# --------------------------------------------------------------------------------------------
# the snapshot values
# --------------------------------------------------------------------------------------------
def test_a_fresh_service_reports_nothing() -> None:
    svc = RetrainingService(db_session_factory=MagicMock())
    assert svc.last_retrain_at is None and svc.last_skip_reason is None and svc.last_skip_at is None


def test_last_retrain_at_is_the_newest_completed_retrain_across_pairs() -> None:
    svc = RetrainingService(db_session_factory=MagicMock())
    svc._last_retrain_at.update({"A::1h": _T1, "B::1h": _T2})
    assert svc.last_retrain_at == _T2


def test_last_skip_reason_is_closed_whatever_is_stored() -> None:
    svc = RetrainingService(db_session_factory=MagicMock())
    for reason in SKIP_REASONS:
        svc._last_skip_reason = reason
        assert svc.last_skip_reason == reason
    svc._last_skip_reason = "an open value with detail"
    assert svc.last_skip_reason is None


def test_the_service_and_the_health_model_share_one_vocabulary() -> None:
    assert SKIP_REASONS == get_args(RetrainSkipReason)


# --------------------------------------------------------------------------------------------
# recording the reason
# --------------------------------------------------------------------------------------------
async def test_a_kill_switch_skip_is_recorded_and_is_not_a_retrain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    svc, ran = _with_job(monkeypatch)
    kill_switch.latch_in_memory("test")
    await svc._check_and_retrain("BTC/USDT", "1h")
    assert svc.last_skip_reason == "kill_switch_active" and not ran
    assert svc.last_retrain_at is None and svc._last_retrain_at == {}  # a skip never advances it


async def test_a_busy_skip_is_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    svc, ran = _with_job(monkeypatch)
    busy = admission.try_acquire("backtest")
    await svc._check_and_retrain("BTC/USDT", "1h")
    assert svc.last_skip_reason == "busy" and not ran and admission._held is busy


async def test_a_started_retrain_clears_the_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    svc, ran = _with_job(monkeypatch)
    svc._last_skip_reason = "busy"
    await svc._check_and_retrain("BTC/USDT", "1h")
    assert len(ran) == 1 and svc.last_skip_reason is None


async def test_last_skip_at_moves_with_every_skip_and_is_aware_utc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter(range(1, 100))

    class Clock:
        @staticmethod
        def now(tz: Any = None) -> datetime:
            return datetime(2026, 1, 1, tzinfo=tz) + timedelta(seconds=next(ticks))

    monkeypatch.setattr(retraining_module, "datetime", Clock)
    svc, _ran = _with_job(monkeypatch)
    kill_switch.latch_in_memory("test")
    await svc._check_and_retrain("BTC/USDT", "1h")  # skip 1: the kill switch
    assert svc.last_skip_at == datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC)
    kill_switch.reset_state_for_tests()
    busy = admission.try_acquire("backtest")
    await svc._check_and_retrain("BTC/USDT", "1h")  # skip 2: busy
    assert svc.last_skip_at == datetime(2026, 1, 1, 0, 0, 2, tzinfo=UTC)
    busy.release()
    svc._wait_after_clear = True
    await svc._check_and_retrain("BTC/USDT", "1h")  # skip 3: the grace deferral
    assert svc.last_skip_at == datetime(2026, 1, 1, 0, 0, 3, tzinfo=UTC)
    svc._wait_after_clear = False
    await svc._check_and_retrain("BTC/USDT", "1h")  # a retrain starts: the time stays
    assert svc.last_skip_at == datetime(2026, 1, 1, 0, 0, 3, tzinfo=UTC)
    assert svc.last_skip_at is not None and svc.last_skip_at.tzinfo == UTC


# --------------------------------------------------------------------------------------------
# one poll of grace after a clear
# --------------------------------------------------------------------------------------------
async def test_after_a_clear_one_whole_poll_passes_before_any_retrain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen, ran, logs = await _drive(monkeypatch, ["latch", "clear", "clear"])
    assert seen == [
        (0, None, True),  # before poll 1
        (0, "kill_switch_active", True),  # poll 1: latched, both pairs refused
        (0, "kill_switch_cleared_wait", True),  # poll 2: cleared, both deferred, slot handed back
        (2, None, True),  # poll 3: both pairs retrained (no burst before, none held back after)
    ]  # the fourth lookup is the one that ends the loop
    deferred = [e for e in logs if e["event"] == "retraining_service.deferred_after_kill_switch"]
    assert [e["symbol"] for e in deferred] == [
        "BTC/USDT",
        "ETH/USDT",
    ]
    assert len([e for e in logs if e["event"] == "admission.skipped_kill_switch"]) == 2
    assert [r["symbol"] for r in ran] == ["BTC/USDT", "ETH/USDT"]


async def test_without_a_latch_the_first_poll_retrains_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen, _ran, logs = await _drive(monkeypatch, ["clear", "clear"])
    assert seen[1] == (2, None, True)  # both pairs retrained in poll 1
    assert not [e for e in logs if e["event"] == "retraining_service.deferred_after_kill_switch"]


async def test_a_busy_slot_earns_no_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    svc, ran = _with_job(monkeypatch)
    busy = admission.try_acquire("backtest")
    await svc._check_and_retrain("BTC/USDT", "1h")  # refused as busy: not a latch
    assert svc._skipped_for_kill_switch is False
    busy.release()
    await svc._check_and_retrain("BTC/USDT", "1h")
    assert len(ran) == 1


async def test_a_relatch_during_the_grace_poll_restarts_the_grace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def relatch(call: int) -> None:
        if call == 3:  # poll 2, first pair deferred: the latch comes back before the second pair
            kill_switch.latch_in_memory("test")

    seen, ran, _logs = await _drive(monkeypatch, ["latch", "clear", "clear", "clear"], relatch)
    assert seen[2] == (0, "kill_switch_active", True)  # the second pair was refused again
    assert seen[3] == (0, "kill_switch_cleared_wait", True)  # so poll 3 is a grace poll again
    assert seen[4] == (2, None, True) and len(ran) == 2  # and only poll 4 retrains


async def test_busy_then_free_inside_the_grace_poll_still_defers_the_second_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: list[Any] = []

    def slot(call: int) -> None:
        if call == 2:  # end of poll 1: someone else takes the slot
            kill_switch.reset_state_for_tests()  # (the gate would refuse while the latch is on)
            held.append(admission.try_acquire("backtest"))
        if call == 3:  # poll 2, first pair refused as busy: the slot is freed
            held.pop().release()

    seen, ran, _logs = await _drive(monkeypatch, ["latch", "clear", "clear"], slot)
    assert seen[1] == (0, "kill_switch_active", False)  # the slot is held going into poll 2
    assert seen[2] == (0, "kill_switch_cleared_wait", True)  # busy, then the second pair deferred
    assert seen[3] == (2, None, True) and len(ran) == 2  # poll 3 retrains both


# --------------------------------------------------------------------------------------------
# the health snapshot
# --------------------------------------------------------------------------------------------
def _health(rsvc: Any) -> dict[str, Any]:
    container = MagicMock()
    container.background_tasks.context_poller = None
    container.services.retraining_service = rsvc
    container.run_registry.active_run_ids = MagicMock(return_value=[])
    body: dict[str, Any] = _make_app(container).get("/api/v1/health/background").json()
    return body["retraining_service"]


def test_health_surfaces_the_three_fields_from_a_real_service() -> None:
    svc = RetrainingService(db_session_factory=MagicMock())
    svc._last_retrain_at["A::1h"] = _T2
    svc._last_skip_reason = "kill_switch_active"
    svc._last_skip_at = _T1
    out = _health(svc)
    assert out["last_retrain_at"] == "2026-02-01T00:00:00Z"
    assert out["last_skip_reason"] == "kill_switch_active"
    assert out["last_skip_at"] == "2026-01-01T00:00:00Z"
    assert set(out) == {
        "configured",
        "running",
        "min_trades_for_retrain",
        "check_interval_seconds",
        "last_retrain_at",
        "last_skip_reason",
        "last_skip_at",
    }


def test_health_is_null_for_a_service_without_the_fields_or_with_open_values() -> None:
    bare = MagicMock(spec=["running", "min_trades_for_retrain", "check_interval_seconds"])
    assert _health(bare)["last_skip_reason"] is None and _health(bare)["last_retrain_at"] is None
    assert _health(bare)["last_skip_at"] is None
    leaky = MagicMock()
    leaky.last_skip_reason = "an open value with detail"
    leaky.last_retrain_at = "not a datetime"
    leaky.last_skip_at = "not a datetime either"
    out = _health(leaky)
    assert out["last_skip_reason"] is None and out["last_retrain_at"] is None
    assert out["last_skip_at"] is None


# --------------------------------------------------------------------------------------------
# no new consultation of the kill switch, no new reach into the safety paths
# --------------------------------------------------------------------------------------------
def test_the_service_learns_of_a_clear_without_asking_the_kill_switch() -> None:
    source = (_ROOT / "apps/api/services/retraining.py").read_text()
    assert "kill_switch." not in source and "import kill_switch" not in source
    assert "from api.services import admission, egress_budget\n" in source  # no new service import


def test_the_producers_are_named_only_by_the_retraining_service() -> None:
    names = ("_wait_after_clear", "_skipped_for_kill_switch", "SKIP_POST_CLEAR_WAIT")
    named = {
        p.relative_to(_ROOT).as_posix()
        for root in ("apps", "packages")
        for p in (_ROOT / root).rglob("*.py")
        if any(n in p.read_text() for n in names)
    }
    assert named == {"apps/api/services/retraining.py"}


def _health_flaws(src: str) -> list[str]:
    """Imports of the retraining or admission modules, and any attribute read off ``rsvc``."""
    flaws = []
    for node in ast.walk(ast.parse(src)):
        names = [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        names += (
            [a.name for a in node.names] if isinstance(node, ast.Import | ast.ImportFrom) else []
        )
        flaws += [n for n in names if "retraining" in n or "admission" in n]
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            flaws += [f"rsvc.{node.attr}"] if node.value.id == "rsvc" else []
    return flaws


def test_the_health_endpoint_reads_the_retraining_service_only_through_getattr() -> None:
    assert _health_flaws((_ROOT / "apps/api/routers/health.py").read_text()) == []
    for planted in (
        "from api.services import retraining\n",
        "from api.services.retraining import SKIP_REASONS\n",
        "import api.services.admission as adm\n",
        "from api.services import admission\n",
        "x = rsvc.last_skip_reason\n",
    ):
        assert _health_flaws(planted), planted
