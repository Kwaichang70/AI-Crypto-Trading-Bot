"""CF-97-24(4)(b): transaction-local DB time limits for backtest/optimize persist and pruning.

Never imported by stop, kill switch, health or engines (AST-pinned).  No idle-in-transaction
timeout here: CF-97-21 / CF-97-42.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Final, Literal

import structlog
from fastapi import HTTPException
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from api.config import get_settings
from common.metrics import metrics

Kind = Literal["backtest", "optimize", "idempotency_prune", "retention"]
_STATES: Final = ("57014", "55P03", "25P03")  # statement timeout/cancel, lock timeout, idle-in-tx
# ``true`` is SET LOCAL: the limits end with the transaction, so a pooled connection never keeps
# them (RK-9724-02).  Constant text, bound values (SE-9724-01).
_SET: Final = text(
    "SELECT set_config('statement_timeout', :s, true), set_config('lock_timeout', :l, true)"
)
# CF-97-101: the live-state read of a large research request: its own session, 2 s / 1 s.
_SET_SHORT: Final = text(
    "SELECT set_config('statement_timeout', '2s', true), set_config('lock_timeout', '1s', true)"
)
_log = structlog.get_logger("research_tx")


async def apply_short_timeouts(session: AsyncSession) -> None:
    await session.execute(_SET_SHORT)


async def apply_timeouts(session: AsyncSession) -> None:
    cfg = get_settings()
    s, lock = cfg.db_research_statement_timeout_s, cfg.db_research_lock_timeout_s
    await session.execute(_SET, {"s": f"{s}s", "l": f"{lock}s"})


def classify_timeout(exc: BaseException, kind: Kind) -> HTTPException | None:
    """Count and log a timeout SQLSTATE found in ``exc``'s cause/context chain.

    Returns the 503 ``db_timeout`` for the request kinds (backtest, optimize) and ``None`` for the
    maintenance kinds (the caller re-raises the original) and for any other error.
    """
    if not isinstance(exc, Exception):  # never replace a cancellation (DB-9724b-02)
        return None
    err: BaseException | None = exc
    for _ in range(8):
        state = getattr(getattr(err, "orig", err), "sqlstate", None)
        if state in _STATES:
            metrics.increment("db_timeout_total", labels={"code": state, "kind": kind})
            _log.warning("db.timeout", kind=kind, code=state)
            if kind in ("backtest", "optimize"):
                return HTTPException(503, {"code": "db_timeout"}, {"Retry-After": "5"})
            return None
        if err is not None:  # ``from None`` hides the context: do not walk it (DB-9724b-01)
            err = err.__cause__ or (None if err.__suppress_context__ else err.__context__)
    return None


@asynccontextmanager
async def research_tx(session: AsyncSession, kind: Kind) -> AsyncIterator[None]:
    """Apply the limits, then map a timeout inside the block (see ``classify_timeout``)."""
    try:
        await apply_timeouts(session)
        yield
    except Exception as exc:
        if (http := classify_timeout(exc, kind)) is not None:
            raise http from exc
        raise
