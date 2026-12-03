"""CF-97-32 (UQ-97-7): a per-server size limit for history-backed research jobs.

Size is ``ceil((end - start) / timeframe) * n_symbols`` (bar-symbols), the unit of the CF-26-84
operator rule, so the server enforces what was an operator rule.  ``MAX_BACKTEST_BARS`` stays the
hard code ceiling; this is a configurable, lower cap on top of it
(``Settings.job_max_bar_symbols``).  Integer arithmetic on a request that already passed
``check_backtest_request_bounds``.  The refusal body is a closed code plus the server's own
limit, never a request value.

To remove the limit: delete this module, its two call sites (runs.py, optimize.py) and the
Settings field; nothing else depends on it.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import structlog
from fastapi import HTTPException, status

from api.config import get_settings
from api.services.cost_profiles import _as_utc
from common.metrics import metrics
from common.types import TimeFrame
from trading.strategy_engine import _TIMEFRAME_SECONDS

__all__ = ["bar_symbols", "check_job_size"]

_log = structlog.get_logger("research_size")


def bar_symbols(start: datetime, end: datetime, timeframe: TimeFrame, n_symbols: int) -> int:
    """Bars the window needs per symbol (rounded up) times the symbol count."""
    span_us = (_as_utc(end) - _as_utc(start)) // timedelta(microseconds=1)
    tf_us = int(_TIMEFRAME_SECONDS[timeframe]) * 1_000_000
    return -(-span_us // tf_us) * n_symbols


def check_job_size(
    *, kind: str, start: datetime, end: datetime, timeframe: TimeFrame, n_symbols: int
) -> None:
    """422 ``{"code": "job_too_large", "max_bar_symbols": N}`` when above the configured limit."""
    limit = get_settings().job_max_bar_symbols
    size = bar_symbols(start, end, timeframe, n_symbols)
    if size <= limit:
        return
    metrics.increment("research_refused_total", labels={"code": "job_too_large", "kind": kind})
    _log.warning("research.job_too_large", kind=kind, size=size, limit=limit)
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        detail={"code": "job_too_large", "max_bar_symbols": limit},
    )
