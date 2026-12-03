"""CF-97-76: a running optimisation stops at the next combination boundary on a kill-switch latch.

Hermetic (no Postgres, no network, no sleeps): the stop condition is a counter or the real
in-memory latch, flipped from inside a spied combination, so the boundary is exact.
"""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Callable, Generator, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from structlog.testing import capture_logs

from api.config import get_settings
from api.db.models import OptimizationRunORM
from api.services import admission, kill_switch
from common.types import TimeFrame
from tests.conftest import make_bars
from tests.integration.test_wp21_cost_api import (  # noqa: F401  (fixtures + HTTP harness)
    _C,
    _OPT_BARS,
    _OPT_BODY,
    _clean_run_tasks,
    app,  # fixture: requested by name in ``c`` below
)
from tests.unit.test_wp17a_round2_security import _make_engine, _make_request, _make_run
from tests.unit.test_wp23_optimizer_wf import _series
from trading.optimizer import ABORTED_KILL_SWITCH, OptimizationAborted, ParameterOptimizer
from trading.strategies.ma_crossover import MACrossoverStrategy

_ROOT = Path(__file__).resolve().parents[2]
_SYMBOL = "BTC/USD"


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


def _optimizer(stop_when: Callable[[], bool] | None, **kw: Any) -> ParameterOptimizer:
    return ParameterOptimizer(
        strategy_cls=MACrossoverStrategy,
        symbols=[_SYMBOL],
        timeframe=TimeFrame.ONE_HOUR,
        param_grid={"fast_period": [5, 10], "slow_period": [30, 50]},  # 4 combinations
        stop_when=stop_when,
        **kw,
    )


def _spy(monkeypatch: pytest.MonkeyPatch, after: Callable[[int], None] | None = None) -> list[str]:
    """Record every backtest the optimizer starts; ``after(n)`` runs once the n-th has ended."""
    seen: list[str] = []
    original = ParameterOptimizer._run_single_backtest

    async def spy(self: ParameterOptimizer, **kw: Any) -> Any:
        seen.append(kw["strategy_id"])
        out = await original(self, **kw)
        if after is not None:
            after(len(seen))
        return out

    monkeypatch.setattr(ParameterOptimizer, "_run_single_backtest", spy)
    return seen


def _polls(true_from: int) -> Callable[[], bool]:
    """A stop condition that is false for polls ``1..true_from-1`` and true from ``true_from``."""
    count = [0]

    def stop() -> bool:
        count[0] += 1
        return count[0] >= true_from

    return stop


# --------------------------------------------------------------------------------------------
# the optimizer
# --------------------------------------------------------------------------------------------
async def test_no_stop_condition_or_a_false_one_runs_every_combination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _spy(monkeypatch)
    for stop in (None, lambda: False):
        result = await _optimizer(stop).run({_SYMBOL: make_bars(200, symbol=_SYMBOL)})
        assert result.completed_combinations == 4 and result.entries
    assert len(seen) == 8


async def test_the_run_stops_before_the_next_combination_and_returns_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _spy(monkeypatch)
    result = None
    with capture_logs() as logs, pytest.raises(OptimizationAborted) as ei:
        result = await _optimizer(_polls(3)).run({_SYMBOL: make_bars(200, symbol=_SYMBOL)})
    assert result is None  # no partial result exists to rank or return
    assert ei.value.code == ABORTED_KILL_SWITCH == "aborted_kill_switch"
    assert seen == ["opt-0", "opt-1"]  # polled before combination 3, so it never started
    (event,) = [e for e in logs if e["event"] == "optimizer.aborted"]
    assert (event["reason"], event["next_index"], event["completed"]) == (
        "aborted_kill_switch",
        3,
        2,
    )
    assert event == {  # the complete closed field set, bound fields included (R-9776-01)
        "event": "optimizer.aborted",
        "component": "parameter_optimizer",
        "strategy": "MACrossoverStrategy",
        "total_combinations": 4,
        "reason": "aborted_kill_switch",
        "next_index": 3,
        "completed": 2,
        "log_level": "warning",
    }
    assert not [e for e in logs if e["event"] == "optimizer.complete"]


async def test_the_check_is_before_the_combination_not_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _spy(monkeypatch)
    with pytest.raises(OptimizationAborted):
        await _optimizer(_polls(1)).run({_SYMBOL: make_bars(200, symbol=_SYMBOL)})
    assert seen == []  # latched before the first combination: not one backtest was run


async def test_a_latch_on_the_loop_is_seen_at_the_yield(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _spy(monkeypatch)
    asyncio.get_running_loop().call_soon(kill_switch.latch_in_memory, "test")  # lands at the yield
    with pytest.raises(OptimizationAborted):
        await _optimizer(kill_switch.is_active).run({_SYMBOL: make_bars(200, symbol=_SYMBOL)})
    assert seen == []  # the check follows the yield, so the latch is seen before combination 1


async def test_walk_forward_stops_at_the_combination_boundary_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _spy(monkeypatch)
    opt = _optimizer(_polls(2), walk_forward=True, walk_forward_folds=2)
    with pytest.raises(OptimizationAborted):
        await opt.run({_SYMBOL: _series(_SYMBOL, 800, 1)})
    assert seen == ["opt-0-is", "opt-0-fold0", "opt-0-fold1"]  # one whole combination, then stop


async def test_an_abort_is_never_counted_as_a_failed_combination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _spy(monkeypatch)
    with capture_logs() as logs, pytest.raises(OptimizationAborted):
        await _optimizer(_polls(2)).run({_SYMBOL: make_bars(200, symbol=_SYMBOL)})
    assert not [e for e in logs if e["event"] == "optimizer.combination_failed"]


# --------------------------------------------------------------------------------------------
# the route
# --------------------------------------------------------------------------------------------
def _latch_after(n: int) -> Callable[[int], None]:
    return lambda done: kill_switch.latch_in_memory("test") if done == n else None


def test_http_a_latch_mid_run_gives_409_persists_nothing_and_frees_the_slot(
    c: _C, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _spy(monkeypatch, _latch_after(1))
    with (
        patch(
            "api.routers.optimize._fetch_bars_for_backtest", new=AsyncMock(return_value=_OPT_BARS)
        ),
        capture_logs() as logs,
    ):
        resp = c.client.post("/api/v1/optimize", json=_OPT_BODY)
    assert resp.status_code == 409
    assert resp.json() == {"detail": {"code": "aborted_kill_switch"}}
    assert seen == ["opt-0"]  # stopped at the very next boundary
    c.db.add.assert_not_called()  # no optimization_runs row, no entries
    c.db.commit.assert_not_awaited()
    assert admission._held is None  # the single slot is free again
    assert [e for e in logs if e["event"] == "optimize.aborted_kill_switch"]
    (event,) = [e for e in logs if e["event"] == "optimize.aborted_kill_switch"]
    assert event == {  # the complete closed field set, bound fields included (R-9776-01)
        "event": "optimize.aborted_kill_switch",
        "endpoint": "optimize",
        "strategy_name": _OPT_BODY["strategyName"],
        "symbols": _OPT_BODY["symbols"],
        "code": "aborted_kill_switch",
        "log_level": "warning",
    }


def test_http_an_unknown_latch_state_mid_run_is_fail_closed(
    c: _C, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy(monkeypatch, lambda done: kill_switch.mark_unknown() if done == 1 else None)
    with patch(
        "api.routers.optimize._fetch_bars_for_backtest", new=AsyncMock(return_value=_OPT_BARS)
    ):
        resp = c.client.post("/api/v1/optimize", json=_OPT_BODY)
    assert resp.status_code == 409 and resp.json()["detail"] == {"code": "aborted_kill_switch"}
    c.db.add.assert_not_called()


def test_http_after_the_abort_and_a_clear_the_same_request_completes_and_persists(
    c: _C, monkeypatch: pytest.MonkeyPatch
) -> None:
    _spy(monkeypatch, _latch_after(1))
    with patch(
        "api.routers.optimize._fetch_bars_for_backtest", new=AsyncMock(return_value=_OPT_BARS)
    ):
        assert c.client.post("/api/v1/optimize", json=_OPT_BODY).status_code == 409
        kill_switch.reset_state_for_tests()
        # the spy only latches after its first-ever backtest, so this second run is not latched
        resp = c.client.post("/api/v1/optimize", json=_OPT_BODY)
    assert resp.status_code == 200, resp.text
    added = [call.args[0] for call in c.db.add.call_args_list]
    assert any(isinstance(row, OptimizationRunORM) for row in added)


# --------------------------------------------------------------------------------------------
# the safety paths and the other jobs never see the check
# --------------------------------------------------------------------------------------------
async def test_stop_and_emergency_stop_never_reach_the_abort_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api.routers.runs import emergency_stop_run, stop_run

    boom = MagicMock(side_effect=AssertionError("a safety path reached the abort check"))
    monkeypatch.setattr(ParameterOptimizer, "_abort_if_requested", boom)
    kill_switch.latch_in_memory("test")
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
        run2 = _make_run(run_mode="live", status="orphaned")
        found.scalar_one_or_none.return_value = run2
        await emergency_stop_run(run2.id, _make_request(), db, reason="incident", flatten=False)
    boom.assert_not_called()


def test_the_stop_condition_is_named_only_by_the_optimizer_and_its_route() -> None:
    names = ("stop_when", "OptimizationAborted", "ABORTED_KILL_SWITCH", "_abort_if_requested")
    named = {
        p.relative_to(_ROOT).as_posix()
        for root in ("apps", "packages")
        for p in (_ROOT / root).rglob("*.py")
        if any(n in p.read_text() for n in names)
    }
    assert named == {"apps/api/routers/optimize.py", "packages/trading/optimizer.py"}


def test_the_trading_package_imports_nothing_from_the_api() -> None:
    files = sorted((_ROOT / "packages/trading").rglob("*.py"))
    assert _ROOT / "packages/trading/optimizer.py" in files  # the old single-file case is covered
    for path in files:
        tree = ast.parse(path.read_text())
        modules = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)] + [
            a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names
        ]
        assert not [m for m in modules if m == "api" or m.startswith("api.")], path.name


def _walk_forward_args(src: str) -> list[str | None]:
    calls = (n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call))
    kws = [k for n in calls if ast.unparse(n.func) == "ParameterOptimizer" for k in n.keywords]
    return [k.arg for k in kws if k.arg is None or "walk_forward" in k.arg]


def test_the_api_never_enables_walk_forward() -> None:
    assert _walk_forward_args((_ROOT / "apps/api/routers/optimize.py").read_text()) == []
    assert _walk_forward_args("ParameterOptimizer(walk_forward=True)") == ["walk_forward"]
    assert _walk_forward_args("ParameterOptimizer(**kw)") == [None]  # an unpacked dict too
