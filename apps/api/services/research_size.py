"""CF-97-32 (UQ-97-7): a per-server size limit for history-backed research jobs.

Size is ``ceil((end - start) / timeframe) * n_symbols`` (bar-symbols), the unit of the CF-26-84
operator rule, so the server enforces what was an operator rule.  ``MAX_BACKTEST_BARS`` stays the
hard code ceiling; this is a configurable, lower cap on top of it
(``Settings.job_max_bar_symbols``).  Integer arithmetic on a request that already passed
``check_backtest_request_bounds``.  The refusal body is a closed code plus the server's own
limit (a closed ``reason`` too when a live run lowers it to 50,000), never a request value.

To remove the limit: delete this module, its two call sites, the startup call in ``main.py``
and the Settings field.  ``admission`` and ``live_presence`` do not import this module.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta

import structlog
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import get_settings
from api.db.research_tx import apply_short_timeouts
from api.services import live_presence
from api.services.cost_profiles import _as_utc
from common.logging import exc_log_fields
from common.metrics import metrics
from common.types import TimeFrame
from trading.strategy_engine import _TIMEFRAME_SECONDS

__all__ = ["bar_symbols", "check_job_size", "effective_limit", "log_override_armed"]

_log = structlog.get_logger("research_size")


def bar_symbols(start: datetime, end: datetime, timeframe: TimeFrame, n_symbols: int) -> int:
    """Bars the window needs per symbol (rounded up) times the symbol count."""
    span_us = (_as_utc(end) - _as_utc(start)) // timedelta(microseconds=1)
    tf_us = int(_TIMEFRAME_SECONDS[timeframe]) * 1_000_000
    return -(-span_us // tf_us) * n_symbols


# The states the smoke exclusivity check counts as a live run (``runs.py``), the same predicate.
LIVE_STATES = ("running", "orphaned", "resuming")
Factory = Callable[[], AbstractAsyncContextManager[AsyncSession]]


async def effective_limit(factory: Factory | None = None) -> tuple[int, str | None]:
    """(limit, reason): the floor while a live run is present (in-process, then the database).

    Own session, 2 s / 1 s; any error gives the floor with ``live_state_unknown``; a cancellation
    passes through.
    """
    if (why := live_presence.reason()) is not None:
        return live_presence.LIVE_FLOOR, why
    try:
        from api.db.models import RunORM
        from api.db.session import get_session_factory

        async with (factory or get_session_factory())() as session:
            await apply_short_timeouts(session)
            q = select(RunORM.id).where(RunORM.run_mode == "live", RunORM.status.in_(LIVE_STATES))
            if (await session.execute(q.limit(1))).first() is not None:
                return live_presence.LIVE_FLOOR, "live_run_present"
    except Exception as exc:
        metrics.increment("live_state_read_failed_total")
        _log.warning("research.live_state_unknown", **exc_log_fields(exc))
        return live_presence.LIVE_FLOOR, "live_state_unknown"
    return get_settings().job_max_bar_symbols, None


def log_override_armed() -> None:
    if (n := get_settings().job_max_bar_symbols) > live_presence.LIVE_FLOOR:
        _log.warning("research.limit_override_armed", configured=n, floor=live_presence.LIVE_FLOOR)


async def check_job_size(
    *, kind: str, start: datetime, end: datetime, timeframe: TimeFrame, n_symbols: int,
    factory: Factory | None = None,
) -> int:
    """422 ``job_too_large``; returns the size.  ``reason`` and the floor appear only when the live
    floor changed the outcome (configured >= size > floor), the only case that reads the db."""
    limit = get_settings().job_max_bar_symbols
    size = bar_symbols(start, end, timeframe, n_symbols)
    if size <= min(limit, live_presence.LIVE_FLOOR):
        return size
    detail: dict[str, object] = {"code": "job_too_large", "max_bar_symbols": limit}
    if size <= limit:
        limit, why = await effective_limit(factory)
        if size <= limit:
            return size
        detail = {**detail, "max_bar_symbols": limit, "reason": why}
        metrics.increment("research_limit_clamped_total", labels={"kind": kind, "reason": str(why)})
        _log.warning("research.limit_clamped", kind=kind, size=size, reason=why)
    metrics.increment("research_refused_total", labels={"code": "job_too_large", "kind": kind})
    _log.warning("research.job_too_large", kind=kind, size=size, limit=limit)
    raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=detail)
