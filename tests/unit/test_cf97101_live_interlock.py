"""CF-97-101 (CF-26-84 T2): research above 50,000 yields to a live run, and live to a large job.

Hermetic: planted synchronous interleavings, fake sessions, the shared HTTP harness for the abort
codes.  What needs Postgres (the predicate on real rows, the real races) is on the evidence list.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import re
import secrets
from collections.abc import Callable, Generator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from structlog.testing import capture_logs

from api.config import get_settings
from api.db import research_tx
from api.services import admission, kill_switch, live_presence, research_size, spawn_hooks
from common.types import TimeFrame
from tests.integration import test_wp21_cost_api as _h
from tests.unit.test_cf9776_optimize_abort import _spy

_C, _OPT_BARS, _OPT_BODY = _h._C, _h._OPT_BARS, _h._OPT_BODY
app, _clean_run_tasks = _h.app, _h._clean_run_tasks  # fixtures, requested by name
_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2026, 1, 1, tzinfo=UTC)
_BIG = 60_000
_BODY422 = {"code": "job_too_large", "max_bar_symbols": 50_000}


class _Rec:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, str]]] = []

    def increment(self, name: str, *a: Any, labels: dict[str, str] | None = None) -> None:
        self.calls.append((name, labels or {}))

    def gauge(self, *a: Any, **k: Any) -> None: ...

    observe = gauge


def _reset_all() -> None:
    for reset in (get_settings.cache_clear, admission._reset_for_tests,
                  live_presence._reset_for_tests, kill_switch.reset_state_for_tests):  # fmt: skip
        reset()


@pytest.fixture(autouse=True)
def _clean(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://test:test@localhost:5432/test")
    _reset_all()
    yield
    _reset_all()


@pytest.fixture()
def rec(monkeypatch: pytest.MonkeyPatch) -> _Rec:
    r = _Rec()
    for mod in (live_presence, admission, research_size):
        monkeypatch.setattr(mod, "metrics", r)
    return r


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [1000.0]
    monkeypatch.setattr(live_presence, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


@pytest.fixture()
def c(app: Any) -> Generator[_C, None, None]:
    client = _C(app)
    yield client
    client.close()


def _limit(monkeypatch: pytest.MonkeyPatch, value: int) -> None:
    monkeypatch.setenv("JOB_MAX_BAR_SYMBOLS", str(value))
    get_settings.cache_clear()


async def _check(size: int, factory: Any = None, kind: str = "backtest") -> int:
    end = _T0 + timedelta(hours=size)
    return await research_size.check_job_size(
        kind=kind, start=_T0, end=end, timeframe=TimeFrame.ONE_HOUR, n_symbols=1, factory=factory
    )


class _Fac:
    """Session factory and session in one: records its statements; ``found`` is the live answer."""

    def __init__(self, found: bool | BaseException = False) -> None:
        self.found, self.stmts = found, []  # type: ignore[var-annotated]

    def __call__(self) -> Any:
        return contextlib.nullcontext(self)  # supports ``async with`` since 3.10

    async def execute(self, q: Any) -> Any:
        self.stmts.append(q)
        if isinstance(self.found, BaseException):
            raise self.found
        return SimpleNamespace(first=lambda: (1,) if self.found else None)


async def _done() -> asyncio.Task[None]:
    t = asyncio.ensure_future(asyncio.sleep(0))
    await t
    return t


async def _task() -> asyncio.Task[None]:
    return asyncio.ensure_future(asyncio.sleep(3600))


# --------------------------------------------------------------------------------------------
# live_presence: intent, TTL, hosted owner semantics
# --------------------------------------------------------------------------------------------
def test_intent_is_keyed_idempotent_and_prunes_at_its_ttl(rec: _Rec, clock: list[float]) -> None:
    assert live_presence.live_begin("a", "live") and live_presence.reason() == "live_run_starting"
    live_presence.live_abort("a")
    live_presence.live_abort("a")  # a double abort is harmless
    assert live_presence.reason() is None and not live_presence._intent
    live_presence.live_begin("b", "promote")
    clock[0] += live_presence.INTENT_TTL_S - 1
    assert live_presence.reason() == "live_run_starting"
    clock[0] += 2
    with capture_logs() as logs:
        assert live_presence.reason() is None
    assert rec.calls == [("live_intent_expired_total", {"mode": "promote"})]
    assert logs == [{"event": "live_presence.intent_expired", "mode": "promote",
                     "log_level": "warning"}]  # fmt: skip


async def test_hosted_has_owner_semantics_and_a_done_owner_is_absent() -> None:
    old, new = await _task(), await _task()
    live_presence.register_hosted("r", old)
    live_presence.register_hosted("r", new)  # a resume reuses the run id
    live_presence.unregister_hosted("r", old)  # the old task's callback must not remove it
    assert live_presence.reason() == "live_run_present"
    live_presence.unregister_hosted("r", new)
    assert live_presence.reason() is None
    done = await _done()
    live_presence.register_hosted("d", done)
    assert live_presence.reason() is None  # an owner that finished counts as absent
    for t in (old, new):
        t.cancel()


async def test_the_spawn_hook_registers_live_first_consumes_the_intent_and_unregisters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*a: Any, **k: Any) -> None:
        raise ValueError("egress")

    monkeypatch.setattr(spawn_hooks.egress_budget, "register", boom)
    live_presence.live_begin("r", "live")
    task = asyncio.ensure_future(asyncio.sleep(0))
    spawn_hooks.on_run_spawned("r", "live", ["BTC/EUR"], "1h", task)
    assert "r" in live_presence._hosted and "r" not in live_presence._intent
    await task
    await asyncio.sleep(0)
    assert live_presence._hosted == {}
    paper = asyncio.ensure_future(asyncio.sleep(0))
    spawn_hooks.on_run_spawned("p", "paper", ["BTC/EUR"], "1h", paper)
    assert live_presence._hosted == {}
    await paper


# --------------------------------------------------------------------------------------------
# the two race orders, planted interleavings (create = "live", promote = "promote")
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["live", "promote"])
async def test_live_first_then_a_large_job_is_refused_422_without_retry_after(
    rec: _Rec, mode: str
) -> None:
    assert live_presence.live_begin("r", mode)
    with pytest.raises(admission.ResearchLimitRefused) as ei:
        admission.try_acquire("backtest", size=_BIG)
    assert ei.value.status_code == 422 and ei.value.headers is None
    assert ei.value.detail == {**_BODY422, "reason": "live_run_starting"}
    assert rec.calls == [  # every 422 counts once: the refusal and the clamp
        ("research_refused_total", {"code": "job_too_large", "kind": "backtest"}),
        ("research_limit_clamped_total", {"kind": "backtest", "reason": "live_run_starting"}),
    ]
    assert admission._held is None and live_presence._research is None
    admission.try_acquire("backtest", size=50_000).release()  # at the floor: admitted
    admission.try_acquire("ml_train").release()  # no size: never clamped
    live_presence.live_abort("r")
    live_presence.register_hosted("h", await _task())
    with pytest.raises(admission.ResearchLimitRefused) as ei2:
        admission.try_acquire("optimize", size=_BIG)
    assert ei2.value.detail["reason"] == "live_run_present"  # type: ignore[index]


@pytest.mark.parametrize("mode", ["live", "promote"])
async def test_a_large_job_first_then_live_is_refused_and_leaves_no_intent(
    rec: _Rec, clock: list[float], mode: str
) -> None:
    lease = admission.try_acquire("backtest", size=_BIG)
    with capture_logs() as logs:
        assert live_presence.live_begin("r", mode) is False
    assert not live_presence._intent
    assert ("live_refused_total", {"code": "research_job_running", "mode": mode}) in rec.calls
    assert logs == [{"event": "live.refused_research_job", "mode": mode, "log_level": "warning"}]
    lease.release()
    with pytest.raises(admission.ResearchLimitRefused) as ei:  # live wins: the flag is armed
        admission.try_acquire("backtest", size=_BIG)
    assert ei.value.detail["reason"] == "live_run_starting"  # type: ignore[index]
    assert live_presence.live_begin("r", mode)  # the live retry after the job ended succeeds
    live_presence.live_abort("r")
    clock[0] += live_presence.PENDING_S + 1  # the flag expires by itself
    admission.try_acquire("backtest", size=_BIG).release()


async def test_the_research_record_is_cleared_on_release_and_on_leak_recovery() -> None:
    lease = admission.try_acquire("backtest", size=50_000)
    assert live_presence.live_begin("r", "live")  # a job at the floor never blocks a live create
    lease.release()
    live_presence.live_abort("r")
    admission.try_acquire("backtest", size=_BIG).release()
    assert live_presence._research is None
    lease = admission.try_acquire("backtest", size=_BIG)
    done = await _done()
    lease.task = done  # the owner is gone: the slot is a leak, recovered by the next acquire
    admission.try_acquire("optimize", size=10).release()
    assert live_presence._research is None and admission._held is None


async def test_a_pending_bound_thread_keeps_the_record_active_like_leaked() -> None:
    lease = admission.try_acquire("backtest", size=_BIG)
    done = await _done()
    lease.task = done  # the request task ended ...
    fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    lease.bind_thread(fut)  # ... but its thread is still running
    assert live_presence.live_begin("r", "live") is False  # R-97101-16: _leaked() agrees
    fut.set_result(None)
    await asyncio.sleep(0)
    assert live_presence.live_begin("r", "live") is True


# --------------------------------------------------------------------------------------------
# effective limit: the table, fail-closed, the 2 s / 1 s read, the predicate
# --------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("configured", "size", "found", "reads", "reason"),
    [
        (50_000, 50_000, True, 0, None),  # the default never reads
        (100_000, 40_000, True, 0, None),  # at or below the floor: admitted, no read
        (100_000, _BIG, False, 1, None),  # above the floor, no live row: admitted
        (100_000, _BIG, True, 1, "live_run_present"),
        (100_000, 150_000, True, 0, "configured"),  # above configured: today's body, no read
    ],
)
async def test_check_job_size_table(
    monkeypatch: pytest.MonkeyPatch, rec: _Rec, configured: int, size: int, found: bool,
    reads: int, reason: str | None,
) -> None:  # fmt: skip
    _limit(monkeypatch, configured)
    fac = _Fac(found)
    if reason is None:
        assert await _check(size, fac) == size
    else:
        with pytest.raises(Exception) as ei:
            await _check(size, fac)
        body = ei.value.detail  # type: ignore[attr-defined]
        if reason == "configured":
            assert body == {"code": "job_too_large", "max_bar_symbols": 100_000}
            assert [n for n, _ in rec.calls] == ["research_refused_total"]
        else:
            assert body == {**_BODY422, "reason": reason}
            assert {n for n, _ in rec.calls} == {"research_limit_clamped_total",
                                                 "research_refused_total"}  # fmt: skip
    assert len(fac.stmts) == (2 if reads else 0)  # the 2 s / 1 s limit, then the SELECT


async def test_in_process_state_answers_without_a_read_and_an_intent_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limit(monkeypatch, 100_000)
    fac = _Fac(False)
    live_presence.live_begin("r", "live")
    with pytest.raises(Exception) as ei:
        await _check(_BIG, fac)
    assert ei.value.detail["reason"] == "live_run_starting" and fac.stmts == []  # type: ignore[attr-defined]


async def test_the_read_is_2s_1s_on_its_own_session_and_uses_the_smoke_predicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _limit(monkeypatch, 100_000)
    fac = _Fac(False)
    await _check(_BIG, fac)
    assert fac.stmts[0] is research_tx._SET_SHORT
    assert "'2s'" in str(research_tx._SET_SHORT) and "'1s'" in str(research_tx._SET_SHORT)
    sql = str(fac.stmts[1].compile(compile_kwargs={"literal_binds": True}))
    assert "runs.run_mode = 'live'" in sql and "LIMIT 1" in sql
    assert all(f"'{s}'" in sql for s in research_size.LIVE_STATES)
    assert research_size.LIVE_STATES == ("running", "orphaned", "resuming")
    assert (
        'RunORM.status.in_(("running", "orphaned", "resuming"))'
        in (_ROOT / "apps/api/routers/runs.py").read_text()
    )  # the smoke exclusivity site: the same predicate, unedited
    assert "db" not in inspect.signature(research_size.effective_limit).parameters


async def test_a_failed_read_is_fail_closed_logged_without_text_and_a_cancel_passes(
    monkeypatch: pytest.MonkeyPatch, rec: _Rec
) -> None:
    _limit(monkeypatch, 100_000)
    canary = secrets.token_hex(12)
    with capture_logs() as logs, pytest.raises(Exception) as ei:
        await _check(_BIG, _Fac(RuntimeError(canary)))
    assert ei.value.detail == {**_BODY422, "reason": "live_state_unknown"}  # type: ignore[attr-defined]
    assert ("live_state_read_failed_total", {}) in rec.calls
    warn = [e for e in logs if e["event"] == "research.live_state_unknown"]
    assert len(warn) == 1 and canary not in repr(logs) and warn[0]["error_type"] == "RuntimeError"
    with pytest.raises(asyncio.CancelledError):
        await _check(_BIG, _Fac(asyncio.CancelledError()))


def test_the_startup_line_is_present_only_above_the_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    for value, expected in ((50_000, []), (100_000, [{"configured": 100_000, "floor": 50_000}])):
        _limit(monkeypatch, value)
        with capture_logs() as logs:
            research_size.log_override_armed()
        got = [{k: e[k] for k in ("configured", "floor")} for e in logs]
        assert got == expected and all(e["event"] == "research.limit_override_armed" for e in logs)
    assert (_ROOT / "apps/api/main.py").read_text().count("log_override_armed()") == 1


# --------------------------------------------------------------------------------------------
# the abort code of a live-caused stop (HTTP, the shared harness)
# --------------------------------------------------------------------------------------------
def _post(c: _C, monkeypatch: pytest.MonkeyPatch, size: int, after: Callable[[int], None]) -> Any:
    monkeypatch.setattr("api.routers.optimize.check_job_size", AsyncMock(return_value=size))
    _spy(monkeypatch, after)
    with (
        patch(
            "api.routers.optimize._fetch_bars_for_backtest", new=AsyncMock(return_value=_OPT_BARS)
        ),
        capture_logs() as logs,
    ):
        return c.client.post("/api/v1/optimize", json=_OPT_BODY), logs


def test_http_a_live_request_stops_a_large_optimisation_with_aborted_live_run(
    c: _C, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[bool] = []
    resp, logs = _post(
        c, monkeypatch, _BIG, lambda n: asked.append(live_presence.live_begin("r", "live"))
    )
    assert asked[0] is False  # the job's size record made the live request refuse
    assert resp.status_code == 409 and resp.json() == {"detail": {"code": "aborted_live_run"}}
    (event,) = [e for e in logs if e["event"] == "optimize.aborted_live_run"]
    assert event["code"] == "aborted_live_run"
    assert not [e for e in logs if e["event"] == "optimize.aborted_kill_switch"]
    c.db.add.assert_not_called()
    assert admission._held is None and live_presence._research is None  # slot and record freed


def test_http_the_kill_switch_wins_the_code(c: _C, monkeypatch: pytest.MonkeyPatch) -> None:
    def both(n: int) -> None:
        live_presence.live_begin("r", "live")
        kill_switch.latch_in_memory("test")

    resp, logs = _post(c, monkeypatch, _BIG, both)
    assert resp.json() == {"detail": {"code": "aborted_kill_switch"}}
    assert [e for e in logs if e["event"] == "optimize.aborted_kill_switch"]


def test_http_a_job_at_the_floor_is_never_stopped_by_a_live_request(
    c: _C, monkeypatch: pytest.MonkeyPatch
) -> None:
    resp, _ = _post(c, monkeypatch, 40_000, lambda n: live_presence.live_begin("r", "live"))
    assert resp.status_code == 200  # at or below the floor the job runs to the end


# --------------------------------------------------------------------------------------------
# AST pins: placement, release, never refused, one-way imports (each with planted offenders)
# --------------------------------------------------------------------------------------------
def _read(rel: str) -> str:
    return (_ROOT / rel).read_text()


def _fn(src: str, name: str) -> ast.AsyncFunctionDef:
    return next(
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.AsyncFunctionDef) and n.name == name
    )


def _egress(body: list[ast.stmt]) -> int:
    for k, st in enumerate(body):
        if isinstance(st, ast.If) and "reserve_new_run" in ast.unparse(st.test):
            return k
    raise AssertionError("no egress block")


def _swapped(src: str, name: str) -> str:
    """The r1 order (live_begin after the egress block), planted by swapping the two statements."""
    fn = _fn(src, name)
    i = _egress(fn.body)
    fn.body[i - 1], fn.body[i] = fn.body[i], fn.body[i - 1]
    return ast.unparse(fn)


def _flaws(src: str, name: str) -> list[str]:
    fn, bad = _fn(src, name), []
    body = fn.body
    i = _egress(body)
    prev = body[i - 1]  # SE-97101-09: live_begin sits directly BEFORE the egress reservation
    if not (isinstance(prev, ast.If) and "live_presence.live_begin(" in ast.unparse(prev.test)):
        return ["live_begin does not directly precede the egress block"]
    if "live_presence.live_abort(" not in ast.unparse(body[i].body[0]):
        bad.append("the egress refusal must abort the intent first")
    text = ast.unparse(prev)
    if "await store.fail(" not in text.split("raise")[0]:
        bad.append("store.fail must precede the 409")
    if "{'code': 'research_job_running'}, {'Retry-After': '5'}" not in text:
        bad.append("409 body or Retry-After")
    for t in (n for n in ast.walk(fn) if isinstance(n, ast.Try) and any(
        h.type is not None and ast.unparse(h.type) == "OwnershipLost" for h in n.handlers
    )):  # fmt: skip
        for h in t.handlers:
            if h.type is not None and ast.unparse(h.type) in {"OwnershipLost", "BaseException"}:
                if "live_presence.live_abort(" not in ast.unparse(h.body[0]):
                    bad.append(f"{ast.unparse(h.type)} branch: abort is not the first statement")
    return bad


@pytest.mark.parametrize(
    ("name", "var"), [("create_run", "run_id"), ("promote_to_live", "new_run_id")]
)
def test_pin_placement_and_release_of_the_live_intent(name: str, var: str) -> None:
    src = _read("apps/api/routers/runs.py")
    assert _flaws(src, name) == []
    fail = "await store.fail(key=_idempotency_key, claimed_run_id=_claim.claimed_run_id)\n"
    fail += "        raise HTTPException(409,"
    assert fail in src
    assert _flaws(src.replace(fail, "raise HTTPException(409,"), name)  # the claim must be failed
    assert _flaws(src.replace('{"Retry-After": "5"}', "{}"), name)
    assert _flaws(src.replace(f"live_presence.live_abort(str({var}))", "pass"), name)
    assert _flaws(src.replace("live_presence.live_begin(", "live_presence.live_beginx("), name)
    assert _flaws(_swapped(src, name), name)  # the r1 order stacked an egress reservation
    assert _flaws(src.replace("live_presence.live_abort(str(_claim.claimed_run_id))", "pass"), name)


def test_pin_resume_stop_and_the_protection_handlers_never_name_the_refusal() -> None:
    names = ("admission", "research_size", "effective_limit", "live_begin", "check_job_size",
             "ResearchLimitRefused", "live_presence")  # fmt: skip
    src = _read("apps/api/routers/runs.py")
    for fn in ("resume_run", "stop_run", "emergency_stop_run", "clear_entries_latch"):
        text = ast.get_source_segment(src, _fn(src, fn)) or ""
        assert not _named(text, names), fn
    for rel in ("apps/api/routers/emergency.py", "apps/api/routers/circuit_breaker.py",
                "apps/api/routers/health.py", "apps/api/services/kill_switch.py"):  # fmt: skip
        assert not _named(_read(rel), names), rel
        assert _named(_read(rel) + "\nadmission = 1", names)  # a planted offender is seen
    promo = ast.get_source_segment(src, _fn(src, "promote_to_live")) or ""
    only = (
        "admission",
        "research_size",
        "effective_limit",
        "check_job_size",
        "ResearchLimitRefused",
    )
    assert "live_begin" in promo and not _named(promo, only)  # promote may name live_begin only
    assert _named(promo + " check_job_size", only) and _named(promo + " admission", only)


def _named(text: str, names: tuple[str, ...]) -> list[str]:
    return [n for n in names if n in text]


def _factory_calls(src: str) -> list[ast.Call]:
    return [
        n for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call) and ast.unparse(n.func).endswith("check_job_size")
        and any(k.arg == "factory" for k in n.keywords)
    ]  # fmt: skip


def test_pin_no_route_passes_a_session_factory_to_check_job_size() -> None:
    for rel in ("runs", "optimize"):  # the own-session rule: the read never uses the request's
        assert not _factory_calls(_read(f"apps/api/routers/{rel}.py")), rel
    assert _factory_calls("await check_job_size(kind='x', factory=f)")  # a planted offender


def _imports(src: str) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.ImportFrom):
            out |= {n.module or ""} | {f"{n.module}.{a.name}" for a in n.names}
        elif isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
    return out


def test_pin_one_way_imports_and_no_asyncio_primitive_at_import() -> None:
    mod = _read("apps/api/services/live_presence.py")
    assert not [i for i in _imports(mod) if re.search(r"admission|research_size|research_tx", i)]
    assert not re.search(r"asyncio\.(Lock|Event|Queue|Semaphore|Condition|create_task)\(", mod)
    assert mod.count("def _reset_for_tests(") == 1
    users = {
        p.relative_to(_ROOT).as_posix()
        for r in ("apps", "packages")
        for p in (_ROOT / r).rglob("*.py")
        if p.name != "live_presence.py" and "live_presence" in p.read_text()
    }
    for rel, kind in (("runs", "backtest"), ("optimize", "optimize")):
        assert f'try_acquire("{kind}", size=_job_size)' in _read(f"apps/api/routers/{rel}.py")
    assert users == {"apps/api/routers/runs.py", "apps/api/routers/optimize.py",
                     "apps/api/services/admission.py", "apps/api/services/spawn_hooks.py",
                     "apps/api/services/research_size.py"}  # fmt: skip
    assert not [p for p in (_ROOT / "packages").rglob("*.py") if "live_presence" in p.read_text()]
    importers = {
        p.relative_to(_ROOT).as_posix()
        for p in (_ROOT / "apps").rglob("*.py")
        if p.name != "research_size.py"
        and any("research_size" in i for i in _imports(p.read_text()))
    }
    assert importers == {
        "apps/api/routers/runs.py",
        "apps/api/routers/optimize.py",
        "apps/api/main.py",
    }


async def test_a_busy_slot_answers_429_before_the_clamp() -> None:
    live_presence.live_begin("r", "live")
    held = admission.try_acquire("backtest")
    with pytest.raises(admission.AdmissionRefused) as ei:
        admission.try_acquire("backtest", size=_BIG)
    assert ei.value.status_code == 429 and not isinstance(ei.value, admission.ResearchLimitRefused)
    held.release()
