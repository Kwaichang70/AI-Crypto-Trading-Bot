"""CF-97-101 (CF-26-84 T2): live runs and large research jobs in this process.

Neutral: imports nothing from admission, research_size or research_tx; the live paths import only
this.  Loop-only synchronous state, no lock or asyncio primitive (``--workers 1`` is pinned); the
database predicate in research_size is the floor (orphaned, resuming), this is the fast path.
_hosted: run id -> owner task.  _intent: run id -> (deadline, mode) between a live create/promote
check and its spawn (the spawn consumes it, the except branches abort it, the TTL covers the rest).
_pending_until: armed by a refused live request.  _research: (size, lease) of the held job.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Final, Protocol

import structlog

from common.metrics import metrics

LIVE_FLOOR: Final = 50_000
INTENT_TTL_S: Final = 120.0
PENDING_S: Final = 120.0
_log = structlog.get_logger("live_presence")
_hosted: dict[str, asyncio.Task[None]] = {}
_intent: dict[str, tuple[float, str]] = {}
_pending_until = 0.0
_research: tuple[int, _Owner] | None = None


class _Owner(Protocol):  # the admission lease: its task, or its bound thread future
    task: asyncio.Task[Any] | None
    thread: asyncio.Future[Any] | None


def _research_active() -> bool:
    """Same test as ``admission._leaked()``: a bound thread future outranks the request task."""
    if _research is None:
        return False
    o = _research[1]
    return not (o.thread.done() if o.thread is not None else (o.task is None or o.task.done()))


def _prune() -> float:
    now = time.monotonic()
    for rid, (deadline, mode) in list(_intent.items()):
        if deadline <= now:
            del _intent[rid]
            metrics.increment("live_intent_expired_total", labels={"mode": mode})
            _log.warning("live_presence.intent_expired", mode=mode)
    return now


def reason() -> str | None:
    now = _prune()
    if any(not t.done() for t in _hosted.values()):
        return "live_run_present"
    return "live_run_starting" if _intent or _pending_until > now else None


def blocks_large_research() -> bool:
    return reason() is not None


def live_begin(run_id: str, mode: str) -> bool:
    """Check-and-set in one synchronous step; False (pending armed) while a big job runs."""
    global _pending_until
    now = _prune()
    if _research is not None and _research[0] > LIVE_FLOOR and _research_active():
        _pending_until = now + PENDING_S
        labels = {"code": "research_job_running", "mode": mode}
        metrics.increment("live_refused_total", labels=labels)
        _log.warning("live.refused_research_job", mode=mode)
        return False
    _intent[run_id] = (now + INTENT_TTL_S, mode)
    return True


def live_abort(run_id: str) -> None:
    _intent.pop(run_id, None)  # idempotent


def register_hosted(run_id: str, owner: asyncio.Task[None]) -> None:
    _hosted[run_id] = owner
    _intent.pop(run_id, None)  # the spawn consumes the intent


def unregister_hosted(run_id: str, owner: asyncio.Task[None]) -> None:
    if _hosted.get(run_id) is owner:  # an old task must not remove a resumed run's entry
        del _hosted[run_id]


def set_research(size: int, owner: _Owner) -> None:
    global _research
    _research = (size, owner)


def clear_research(owner: object) -> None:
    global _research
    if _research is not None and _research[1] is owner:
        _research = None


def _reset_for_tests() -> None:
    global _pending_until, _research
    _hosted.clear()
    _intent.clear()
    _pending_until, _research = 0.0, None
