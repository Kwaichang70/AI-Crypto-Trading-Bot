"""CF-97-03 P7b: the one shared seam at every paper/live engine spawn site.

Called as ONE synchronous statement directly before ``_RUN_TASKS[...] = task``.  Never raises
(fail-open: a closed ERROR code).  A live spawn is registered in ``live_presence`` first (own
``try``; this also consumes the live create/promote intent), then the run's egress weight.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import structlog

from api.services import egress_budget, live_presence

_log = structlog.get_logger("spawn_hooks")


def on_run_spawned(
    run_id: object, mode: str, symbols: Sequence[str], timeframe: object, task: asyncio.Task[None]
) -> None:
    rid = str(run_id)
    if mode == "live":  # first and in its own try: a raising egress register never hides a live run
        try:
            live_presence.register_hosted(rid, task)
            task.add_done_callback(lambda _task: live_presence.unregister_hosted(rid, task))
        except Exception:
            _log.error("live_presence.registry_unavailable")
    try:
        egress_budget.register(rid, mode, list(symbols), timeframe, task)
        task.add_done_callback(lambda _task: on_run_ended(rid, task))
    except Exception:
        _log.error("egress.registry_unavailable")


def on_run_ended(run_id: str, task: asyncio.Task[None] | None = None) -> None:
    try:
        egress_budget.unregister(run_id, task)
    except Exception:
        _log.error("egress.registry_unavailable")
