"""
apps/api/main.py
----------------
FastAPI application entry point.

Responsibilities
----------------
- Bootstrap structured logging on startup via ``common.logging.configure_logging``
- Initialise and tear down the async database engine via lifespan
- Mount CORS middleware with origins from settings
- Mount request timing + logging middleware (X-Process-Time header, structured log)
- Register all API routers under /api/v1/ with API key authentication
- Expose the /health endpoint (always available, no auth)
- Expose the /api/v1/metrics endpoint (always available, no auth)
- Expose the /api/v1/signals/current endpoint (always available; needs the API key like the rest)
- Start/stop RetrainingService when ml_auto_retrain=True (Sprint 23)
- Recover orphaned paper/live runs left running after a crash/restart (Sprint 24)
- Create TelegramNotifier when TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID are set
- Start CoinGeckoClient, FREDClient, WhaleAlertClient on startup (Sprint 37)
- Create AppContainer and wire all services into it (Sprint 40 Stap 1c)

The ``lifespan`` context manager is the recommended FastAPI pattern for
startup/shutdown logic (replaces deprecated on_event handlers).

Authentication
--------------
When ``require_api_auth=True`` in settings, all /api/v1/* endpoints
(except /health and /api/v1/metrics) require a
valid API key via the ``X-API-Key`` header or ``?api_key=`` query parameter.
See ``api.auth`` for implementation details.
"""

from __future__ import annotations

import platform
import time
from contextlib import asynccontextmanager

# ---------------------------------------------------------------------------
# Fix aiodns DNS failure on Windows.
# aiodns (pulled in by CCXT) uses c-ares which cannot contact Windows DNS
# servers.  Patching aiohttp's DefaultResolver to ThreadedResolver restores
# working async DNS on Windows while keeping aiodns installed for Linux.
# ---------------------------------------------------------------------------
if platform.system() == "Windows":
    try:
        import aiohttp.resolver as _resolver
        from aiohttp.resolver import ThreadedResolver

        _resolver.DefaultResolver = ThreadedResolver
    except ImportError:
        pass
from typing import Any, AsyncIterator, cast

import structlog
from fastapi import Depends, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.auth import require_api_key
from api.body_size_limit import BodySizeLimitMiddleware
from api.config import get_settings, register_settings_secrets, warn_ignored_cost_profile_env
from api.prometheus import setup_prometheus
from api.rate_limit import setup_rate_limiting
from api.services import egress_budget
from api.services.research_size import log_override_armed
from common.logging import configure_logging, exc_log_fields
from common.metrics import metrics

__all__ = ["app", "create_app", "get_telegram_notifier"]

logger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Module-level RetrainingService instance — DEPRECATED: mirror of
# container.services.retraining_service — sunset by Sprint 41
# ---------------------------------------------------------------------------
_retraining_service: Any = None

# ---------------------------------------------------------------------------
# Module-level FearGreedClient instance — DEPRECATED: mirror of
# container.services.fgi_client — sunset by Sprint 41
# ---------------------------------------------------------------------------
_fgi_client: Any = None

# ---------------------------------------------------------------------------
# Module-level CoinGeckoClient instance — DEPRECATED: mirror of
# container.services.coingecko_client — sunset by Sprint 41
# ---------------------------------------------------------------------------
_coingecko_client: Any = None

# ---------------------------------------------------------------------------
# Module-level FREDClient instance — DEPRECATED: mirror of
# container.services.fred_client — sunset by Sprint 41
# ---------------------------------------------------------------------------
_fred_client: Any = None

# ---------------------------------------------------------------------------
# Module-level WhaleAlertClient instance — DEPRECATED: mirror of
# container.services.whale_alert_client — sunset by Sprint 41
# ---------------------------------------------------------------------------
_whale_alert_client: Any = None

# ---------------------------------------------------------------------------
# Module-level equity pruning task — DEPRECATED: mirror of
# container.background_tasks.equity_prune_task — sunset by Sprint 41
# ---------------------------------------------------------------------------
_equity_prune_task: Any = None
_idempotency_prune_task: Any = None  # WP7.0 (SY-70-14)

# ---------------------------------------------------------------------------
# Module-level TelegramNotifier instance — DEPRECATED: mirror of
# container.services.telegram_notifier — sunset by Sprint 41
# ---------------------------------------------------------------------------
_telegram_notifier: Any = None


def get_telegram_notifier() -> Any:
    """Return the TelegramNotifier, or None when not configured.

    Used by routers that want to fire-and-forget trade/alert notifications
    without importing the notifier class directly.

    Reads from the module-level mirror variable which the lifespan writes
    after populating container.services.telegram_notifier.  Router code
    will be migrated to read from app.state.container.services.telegram_notifier
    directly in Stap 1d.
    """
    return _telegram_notifier


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Application lifespan manager.

    Startup (before yield)
    ----------------------
    1.  Configure structured logging with service-level context fields
    2.  Log application boot parameters
    2b. Create AppContainer and attach to app.state.container (Sprint 40 Stap 1c)
    3.  Initialise SQLAlchemy async engine and connection pool
    3a. Load the persisted kill-switch latch (WP1.7a)
    3b. Build the provider clients (FGI, CoinGecko, FRED, Whale Alert) and start the
        context poller (CF-24-01 P5, SY-01-15). The lifespan never awaits a provider.
    3c. Recover orphaned paper/live runs (Sprint 24), after the poller is running
    4.  Start RetrainingService if ml_auto_retrain=True (Sprint 23)
    7.  Telegram notifier (optional — requires TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID)

    Shutdown (after yield)
    ----------------------
    -1. context poller stop -> recorder flush (<= 5 s) -> (clients close in step 3 below)
    0. container.shutdown() — cancels background tasks + run registry
    1. Cancel all active paper/live trading engine tasks (belt-and-suspenders)
    2. Stop RetrainingService if running
    3. Close all external signal clients (FGI, CoinGecko, FRED, Whale Alert)
    4. Close database engine (dispose connection pool)
    5. Log clean shutdown
    """
    global _retraining_service, _telegram_notifier
    global _coingecko_client, _fred_client, _whale_alert_client
    global _fgi_client, _equity_prune_task
    global _idempotency_prune_task

    settings = get_settings()

    # 1. Configure structured logging with service-level context
    configure_logging(
        log_level=settings.log_level,
        json_output=not settings.debug,
        service_name=settings.app_name,
        environment=settings.environment,
    )
    egress_budget.install_log_processor()  # CF-97-03 P7b: live 429s cool the history down
    # CF-36: register every configured secret for exact-match redaction BEFORE
    # the first application log line.
    register_settings_secrets(settings)

    log = structlog.get_logger(__name__)
    if not settings.require_api_auth:
        # CF-97-37: the validator makes this impossible in production.
        log.warning("api.auth_disabled", environment=settings.environment)
    # WP2.1 (SY-21-02): a cost-profile env var is ignored -- say so (names only).
    warn_ignored_cost_profile_env()
    log.info(
        "api.starting",
        app=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
        exchange=settings.exchange_id,
        live_trading_enabled=settings.enable_live_trading,
        api_auth_enabled=settings.require_api_auth,
        ml_auto_retrain=settings.ml_auto_retrain,
    )

    # ------------------------------------------------------------------
    # 2b. Create AppContainer and attach to app.state (Sprint 40 Stap 1c)
    # LS-001: Container created here, before any service is instantiated,
    # so every downstream block can assign into container.services.*.
    # ------------------------------------------------------------------
    from api.container import AppContainer  # noqa: E402

    container = AppContainer(settings=settings)
    app.state.container = container
    log.info("container.created")
    log_override_armed()  # CF-97-101: the raised research limit is visible at startup

    # Store boot timestamp on app state so /health can report uptime.
    app.state.started_at = time.monotonic()

    # ------------------------------------------------------------------
    # 3. Initialise async database engine and connection pool
    # ------------------------------------------------------------------
    from api.db.session import get_engine, get_session_factory

    engine = get_engine()
    app.state.db_engine = engine
    container.db_engine = engine  # LS-001: dual-write; app.state.db_engine preserved for Stap 1d routers
    log.info(
        "db.engine_initialised",
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
    )

    # ------------------------------------------------------------------
    # 3a. WP1.7a (I4): load the persisted kill-switch latch BEFORE
    #     recovering any orphaned run -- a rebuilt engine's own
    #     apply_latch() call (inside run_paper_engine/run_live_engine)
    #     reads this in-memory mirror synchronously, so it MUST already
    #     reflect the persisted state by the time recovery starts
    #     spawning tasks below. A read failure leaves the process
    #     latched (fail-closed) and logs at critical -- recovery still
    #     proceeds (every recovered run just starts pre-latched).
    # ------------------------------------------------------------------
    from api.services import kill_switch as _kill_switch

    try:
        from api.db.session import get_session_factory as _get_session_factory_ks

        _ks_factory = _get_session_factory_ks()
        async with _ks_factory() as _ks_db:
            await _kill_switch.load(_ks_db)
    except Exception:
        # WP1.7a round 2 (S-02, WP17a-C-01): this is a WIDER net than
        # load()'s own internal try/except -- it also catches a failure
        # in session-factory construction or the ``async with`` context-
        # manager entry itself, i.e. anything that could prevent load()
        # from ever running at all. mark_unknown() forces the mirror
        # fail-closed regardless of which of the two failed.
        log.critical("kill_switch.boot_load_error", exc_info=True)
        _kill_switch.mark_unknown()

    # ------------------------------------------------------------------
    # 3b. Provider clients + context poller (CF-24-01 P5, SY-01-15).
    #     The boot warm-ups and the history warmer are gone: nothing here awaits a
    #     provider. The poller's first round is staggered 0-30 s, and an empty book is
    #     a neutral context (SY-01-01). The clients are built WITHOUT ``session=`` so
    #     they keep their verified, env-blind default session (CF-2401-33).
    # ------------------------------------------------------------------
    # A previous lifespan in this process (tests) must not leak its clients into this poller.
    _fgi_client = _coingecko_client = _fred_client = _whale_alert_client = None

    try:
        from data.sentiment import FearGreedClient, set_global_client as _set_fgi

        _fgi_client = FearGreedClient()
        _set_fgi(_fgi_client)
        container.services.fgi_client = _fgi_client  # LS-002
        log.info("fgi_client.started")
    except ImportError:
        log.info("fgi_client.skipped", reason="aiohttp not installed")
    except Exception as exc:
        log.warning("fgi_client.startup_error", **exc_log_fields(exc))

    try:
        from data.market_signals import CoinGeckoClient, set_global_client as _set_cg

        _coingecko_client = CoinGeckoClient()
        _set_cg(_coingecko_client)
        container.services.coingecko_client = _coingecko_client  # LS-002
        log.info("coingecko_client.started")
    except ImportError:
        log.info("coingecko_client.skipped", reason="aiohttp not installed")
    except Exception as exc:
        log.warning("coingecko_client.startup_error", **exc_log_fields(exc))

    if settings.fred_api_key is not None:
        try:
            from data.macro_data import FREDClient, set_global_client as _set_fred

            _fred_client = FREDClient(api_key=settings.fred_api_key.get_secret_value())
            _set_fred(_fred_client)
            container.services.fred_client = _fred_client  # LS-002
            log.info("fred_client.started")
        except ImportError:
            log.info("fred_client.skipped", reason="aiohttp not installed")
        except Exception as exc:
            log.warning("fred_client.startup_error", **exc_log_fields(exc))
    else:
        log.info("fred_client.disabled", reason="FRED_API_KEY not set")

    if settings.whale_alert_api_key is not None:
        try:
            from data.whale_tracker import WhaleAlertClient, set_global_client as _set_whale

            _whale_alert_client = WhaleAlertClient(
                api_key=settings.whale_alert_api_key.get_secret_value()
            )
            _set_whale(_whale_alert_client)
            container.services.whale_alert_client = _whale_alert_client  # LS-002
            log.info("whale_alert_client.started")
        except ImportError:
            log.info("whale_alert_client.skipped", reason="aiohttp not installed")
        except Exception as exc:
            log.warning("whale_alert_client.startup_error", **exc_log_fields(exc))
    else:
        log.info("whale_alert_client.disabled", reason="WHALE_ALERT_API_KEY not set")

    _alerts: Any = None  # CF-24-01 P6: its own try; the poller never depends on it (F5)
    try:
        from api.services.context_alerts import ContextAlertListener

        _alerts = ContextAlertListener(lambda: container.services.telegram_notifier)  # step 7
    except Exception as exc:
        log.error("context_alerts.startup_error", **exc_log_fields(exc))

    # CF-24-01 P7: recorder + boot seed (store read, bounded, never raises, empty book on failure),
    # before the poller so a first sighting cannot pre-empt a stored bucket row.
    _recorder: Any = None
    try:
        from api.services.context_recorder import ContextRecorder
        from api.services.context_store import SqlContextStore

        _recorder = ContextRecorder(SqlContextStore(get_session_factory()), _alerts)
        await _recorder.seed(time.time_ns() // 1_000_000)
    except Exception as exc:
        log.error("context_recorder.startup_error", **exc_log_fields(exc))
        _recorder = None

    try:
        from api.services.context_poller import ContextPoller

        _context_poller = ContextPoller(
            fgi=_fgi_client,
            coingecko=_coingecko_client,
            fred=_fred_client,
            whale=_whale_alert_client,
            listener=_alerts,
            sink=_recorder,
        )
        _poller_task = _context_poller.start()
        # N-5: a dead supervisor cannot report its own death; the done-callback does.
        _poller_task.add_done_callback(_context_poller.on_supervisor_done)
        if _recorder is not None:  # the writer runs only beside a running poller (flush_sink)
            try:  # RK-P7-01: a recorder bug never fails the poller start or registration
                _recorder.start()
            except Exception as exc:
                log.error("context_recorder.startup_error", **exc_log_fields(exc))
        container.background_tasks.context_poller = _context_poller
        log.info("context_poller.started")
    except Exception as exc:
        # Fail-closed: without a poller the book stays empty and the context is neutral.
        log.error("context_poller.startup_error", **exc_log_fields(exc))
        metrics.gauge("mtf_context_poller_alive", 0.0)  # CR-P5-09: the P6 rule sees it
        if _alerts is not None:  # a failed start is a death too; the reminder delivers it
            await _alerts.on_poller_dead()

    # ------------------------------------------------------------------
    # 3c. Recover orphaned paper/live runs (Sprint 24) -- after the poller (SY-01-15)
    # ------------------------------------------------------------------
    try:
        from api.routers.runs import recover_orphaned_runs

        recovered_count = await recover_orphaned_runs()
        if recovered_count > 0:
            log.info("recovery.completed", recovered_count=recovered_count)
        else:
            log.info("recovery.none_found")
    except Exception:
        log.exception("recovery.startup_error")

    # ------------------------------------------------------------------
    # 4. Start RetrainingService if ml_auto_retrain=True (Sprint 23)
    # ------------------------------------------------------------------
    if settings.ml_auto_retrain:
        from api.routers.ml import set_retraining_service
        from api.services.retraining import RetrainingService

        session_factory = get_session_factory()
        _retraining_service = RetrainingService(
            db_session_factory=session_factory,
            model_dir="models/",
            check_interval_seconds=settings.ml_retrain_interval_minutes * 60,
            min_trades_for_retrain=settings.ml_min_trades_for_retrain,
            min_accuracy_threshold=settings.ml_min_accuracy_threshold,
            max_model_versions=settings.ml_max_model_versions,
            exchange_id=settings.exchange_id,
        )
        set_retraining_service(_retraining_service)
        await _retraining_service.start()
        container.services.retraining_service = _retraining_service  # LS-002
        log.info(
            "retraining_service.wired",
            interval_minutes=settings.ml_retrain_interval_minutes,
            min_trades=settings.ml_min_trades_for_retrain,
        )
    else:
        log.info("retraining_service.disabled", reason="ML_AUTO_RETRAIN=false")

    # ------------------------------------------------------------------
    # 6. Equity snapshot pruning (daily background task)
    # ------------------------------------------------------------------
    import asyncio as _asyncio

    # _equity_prune_task global declared at top of function (LS-006)

    async def _equity_prune_loop() -> None:
        """Delete equity snapshots older than retention period, once per day."""
        from api.db.session import get_session_factory as _get_sf
        from api.services.retention import prune_equity_snapshots
        from common.logging import exc_log_fields

        _sf = _get_sf()

        # CR-008: 60s startup delay to let connection pool settle
        try:
            await _asyncio.sleep(60)
        except _asyncio.CancelledError:
            return

        while True:
            try:
                # SY-22-10: policy lives in api.services.retention
                # (paper/live by snapshot timestamp, backtest by
                # runs.created_at, other modes never). No inline DELETE
                # here. The service emits the single ``equity_prune.completed``
                # (per-mode counts, cutoff) or ``equity_prune.partial`` event;
                # this loop deliberately logs nothing on success.
                await prune_equity_snapshots(
                    _sf,
                    retention_days=settings.equity_snapshot_retention_days,
                )
            except _asyncio.CancelledError:
                break
            except Exception as exc:
                # CF-36: type + code location at WARNING, traceback behind DEBUG.
                log.warning("equity_prune.error", **exc_log_fields(exc))
                log.debug("equity_prune.error.trace", exc_info=exc)

            try:
                await _asyncio.sleep(86400)
            except _asyncio.CancelledError:
                break

    _equity_prune_task = _asyncio.create_task(
        _equity_prune_loop(), name="equity_prune"
    )
    container.background_tasks.equity_prune_task = _equity_prune_task  # LS-003
    log.info(
        "equity_prune.scheduled",
        retention_days=settings.equity_snapshot_retention_days,
    )

    # ------------------------------------------------------------------
    # 6a. Idempotency-key pruning (WP7.0, SY-70-14) -- daily, same shape
    # as _equity_prune_loop above.
    # ------------------------------------------------------------------
    async def _idempotency_prune_loop() -> None:
        """Delete idempotency_keys rows whose updated_at is older than the
        configured TTL, once per day."""
        from api.db.session import get_session_factory as _get_sf_idem
        from api.services.idempotency import prune_expired_idempotency_keys

        _sf_idem = _get_sf_idem()

        try:
            await _asyncio.sleep(60)
        except _asyncio.CancelledError:
            return

        while True:
            try:
                deleted = await prune_expired_idempotency_keys(
                    _sf_idem,
                    ttl_hours=settings.idempotency_key_ttl_hours,
                )
                if deleted > 0:
                    log.info(
                        "idempotency_prune.completed",
                        deleted=deleted,
                        ttl_hours=settings.idempotency_key_ttl_hours,
                    )
            except _asyncio.CancelledError:
                break
            except Exception:
                log.warning("idempotency_prune.error", exc_info=True)

            try:
                await _asyncio.sleep(86400)
            except _asyncio.CancelledError:
                break

    _idempotency_prune_task = _asyncio.create_task(
        _idempotency_prune_loop(), name="idempotency_prune"
    )
    # NOTE: tracked via the module-level global only (like the pre-existing
    # _equity_prune_task belt-and-suspenders pattern below), NOT via
    # container.background_tasks -- BackgroundTaskRegistry (container.py)
    # declares a fixed set of dataclass fields and adding a new one is out
    # of WP7.0's scope. Cancelled explicitly in the shutdown sequence below.
    log.info(
        "idempotency_prune.scheduled",
        ttl_hours=settings.idempotency_key_ttl_hours,
    )

    # ------------------------------------------------------------------
    # 6b. Orphan-holding alert repeater (WP1.8a S8)
    # ------------------------------------------------------------------
    from api.services.run_recovery import orphan_holding_repeater

    _orphan_repeater_task = _asyncio.create_task(
        orphan_holding_repeater(), name="orphan_holding_repeater"
    )
    container.background_tasks.orphan_repeater_task = _orphan_repeater_task  # LS-003
    log.info("orphan_repeater.scheduled")

    # ------------------------------------------------------------------
    # 7. Telegram notifier (optional)
    # ------------------------------------------------------------------
    telegram_token = (
        settings.telegram_bot_token.get_secret_value() if settings.telegram_bot_token else ""
    )
    if telegram_token and settings.telegram_chat_id:
        try:
            from trading.telegram import TelegramNotifier

            _telegram_notifier = TelegramNotifier(
                bot_token=telegram_token,
                chat_id=settings.telegram_chat_id,
            )
            container.services.telegram_notifier = _telegram_notifier  # LS-002
            log.info("telegram.configured")  # CF-2401-110: no chat id, no token
        except ImportError:
            log.warning("telegram.skipped", reason="trading.telegram not importable")
        except Exception as exc:
            # CF-2401-110: type + code location only, no exc_info, no .trace sibling.
            log.warning("telegram.startup_error", **exc_log_fields(exc))
    else:
        log.info("telegram.disabled", reason="TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set")

    # ------------------------------------------------------------------
    # Future: Redis connection init goes here
    # ------------------------------------------------------------------

    yield

    # ------------------------------------------------------------------
    # Shutdown sequence
    # ------------------------------------------------------------------
    log.info("api.shutting_down")

    # CF-2401-99: orphan flag first; the poller stop + recorder flush (<= 5 s) must not delay it.
    from api.services.run_orchestrator import mark_shutdown_requested

    # WP1.8a (S5): set BEFORE container.shutdown() cancels the run-registry tasks below, so each
    # run's `except asyncio.CancelledError` branch can tell this graceful shutdown apart from a
    # user-initiated stop_run and write status='orphaned' instead of 'stopped'.
    mark_shutdown_requested()

    # CF-24-01 P5 (SY-01-15): poller stop -> recorder flush (<= 5 s) -> client close (below).
    _poller = container.background_tasks.context_poller
    if _poller is not None:
        try:
            await _poller.stop()
            await _poller.flush_sink(5.0)
        except Exception as exc:
            log.warning("context_poller.shutdown_error", **exc_log_fields(exc))
    if _alerts is not None:  # after the poller and before the notifier closes
        try:
            await _alerts.aclose()
        except Exception as exc:
            log.warning("context_alerts.shutdown_error", **exc_log_fields(exc))

    # ------------------------------------------------------------------
    # 0. container.shutdown() — cancels background tasks + run registry
    #    (LS-004) Must run before the explicit _RUN_TASKS loop below so
    #    run_registry.cancel_all() and background_tasks.cancel_all() fire
    #    first.  The explicit loops beneath are belt-and-suspenders during
    #    the Stap 1c transition period.
    # ------------------------------------------------------------------
    await container.shutdown()

    # Cancel all active paper/live trading engine tasks
    import asyncio

    # _RUN_TASKS moved to api.services.run_orchestrator in Sprint 40 Stap 2b;
    # routers/runs.py re-exports the dict, but mypy strict requires an explicit
    # export (it does not see aliased re-exports as such).
    from api.services.run_orchestrator import _RUN_TASKS

    active_tasks = [t for t in _RUN_TASKS.values() if not t.done()]
    if active_tasks:
        log.info("api.cancelling_engine_tasks", count=len(active_tasks))
        for task in active_tasks:
            task.cancel()
        done, pending = await asyncio.wait(active_tasks, timeout=30.0)
        if pending:
            log.warning(
                "api.engine_tasks_timeout",
                pending_count=len(pending),
            )

    # Stop RetrainingService (Sprint 23)
    if _retraining_service is not None:
        await _retraining_service.stop()
        _retraining_service = None

    # Stop equity snapshot pruning task
    # Belt-and-suspenders: container.shutdown() already cancelled this task above.
    # Remove in Sprint 41 when legacy shutdown paths are consolidated.
    if _equity_prune_task is not None and not _equity_prune_task.done():
        _equity_prune_task.cancel()
        await asyncio.gather(_equity_prune_task, return_exceptions=True)

    # WP7.0 (SY-70-14): same belt-and-suspenders shutdown as the equity
    # prune task above.
    if _idempotency_prune_task is not None and not _idempotency_prune_task.done():
        _idempotency_prune_task.cancel()
        await asyncio.gather(_idempotency_prune_task, return_exceptions=True)

    # Close FearGreedClient session (Sprint 32)
    if _fgi_client is not None:
        try:
            await _fgi_client.close()
        except Exception:
            pass

    # Close CoinGeckoClient session (Sprint 37)
    if _coingecko_client is not None:
        try:
            await _coingecko_client.close()
        except Exception:
            pass

    # Close FREDClient session (Sprint 37)
    if _fred_client is not None:
        try:
            await _fred_client.close()
        except Exception:
            pass

    # Close WhaleAlertClient session (Sprint 37)
    if _whale_alert_client is not None:
        try:
            await _whale_alert_client.close()
        except Exception:
            pass

    # Close TelegramNotifier session
    if _telegram_notifier is not None:
        try:
            await _telegram_notifier.close()
        except Exception:
            pass

    # Close all pooled database connections gracefully
    from api.db.session import dispose_engine

    await dispose_engine()

    log.info("api.stopped")


# ---------------------------------------------------------------------------
# Request timing + logging middleware
# ---------------------------------------------------------------------------

# Paths that are polled frequently by health checkers and Prometheus scrapers.
# Log at DEBUG to avoid drowning production logs with probe noise.
_PROBE_PATHS: frozenset[str] = frozenset({"/health", "/metrics", "/api/v1/metrics"})


async def _request_timing_middleware(request: Request, call_next: Any) -> Response:
    """
    Add X-Process-Time header and emit a structured HTTP request log entry.

    TO-008 (Sprint 44): each request gets a UUID4 ``request_id`` bound into
    the structlog contextvars frame for the lifetime of the call.  Every
    log entry emitted by downstream code (routers, services, even tasks
    spawned with ``contextvars`` inheritance) carries the same id so
    multi-hop traces are correlatable post-incident.  The id is also
    echoed in the ``X-Request-ID`` response header so clients and
    proxies can stitch their own telemetry against it.
    """
    import uuid as _uuid

    import structlog.contextvars as _ctxvars

    request_id = request.headers.get("X-Request-ID") or _uuid.uuid4().hex

    start = time.monotonic()

    _ctxvars.bind_contextvars(request_id=request_id)
    try:
        response = await call_next(request)
    finally:
        _ctxvars.clear_contextvars()

    elapsed_ms = round((time.monotonic() - start) * 1000, 2)
    response.headers["X-Process-Time"] = str(elapsed_ms)
    response.headers["X-Request-ID"] = request_id

    path = request.url.path
    log_fn = logger.debug if path in _PROBE_PATHS else logger.info
    log_fn(
        "http.request",
        method=request.method,
        path=path,
        status_code=response.status_code,
        duration_ms=elapsed_ms,
        request_id=request_id,
    )

    return cast(Response, response)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """Application factory."""
    settings = get_settings()
    # CF-97-37: the docs pages are unauthenticated, so production serves none.
    docs_on = settings.environment != "production"

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "AI Crypto Trading Bot API  -- "
            "backtesting, paper trading, and live trading via CCXT"
        ),
        docs_url="/docs" if docs_on else None,
        redoc_url="/redoc" if docs_on else None,
        openapi_url="/openapi.json" if docs_on else None,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=[
            "Content-Type", "Accept", "Authorization", "X-API-Key", "X-Requested-With",
            "Idempotency-Key",  # WP7.0 (SY-70-15)
        ],
        expose_headers=["X-Process-Time", "Idempotency-Key", "Idempotent-Replay"],
    )

    application.middleware("http")(_request_timing_middleware)
    setup_rate_limiting(application)
    _register_routes(application)
    setup_prometheus(application)

    # WP1.3a round 6 (user decision): added LAST so it is the OUTERMOST
    # middleware layer -- Starlette makes the most-recently-added
    # middleware the outermost one, so this sits outside CORS, request
    # timing AND rate limiting, and runs long before any dependency
    # (auth, pydantic body parsing) ever gets a chance to touch the body.
    application.add_middleware(
        BodySizeLimitMiddleware, max_bytes=settings.max_request_body_bytes
    )

    return application


def _register_routes(application: FastAPI) -> None:
    """Mount all API routers onto the application."""

    @application.get(
        "/health",
        tags=["observability"],
        summary="Service health check",
        response_class=JSONResponse,
    )
    async def health() -> dict[str, Any]:
        from datetime import UTC, datetime as dt

        uptime_seconds = round(time.monotonic() - application.state.started_at, 2)
        return {
            "status": "ok",
            "uptime_seconds": uptime_seconds,
            "version": get_settings().app_version,
            "timestamp": dt.now(tz=UTC).isoformat(),
        }

    @application.get(
        "/api/v1/metrics",
        tags=["observability"],
        summary="In-memory metrics snapshot",
        response_class=JSONResponse,
    )
    async def get_metrics() -> dict[str, Any]:
        from datetime import UTC, datetime as dt

        return {
            "metrics": metrics.get_all(),
            "timestamp": dt.now(tz=UTC).isoformat(),
        }

    from api.routers import circuit_breaker, learning, ml, optimize, orders, portfolio, runs, signals, strategies
    from api.routers import health as health_router_mod  # alias avoids shadowing the local `/health` handler
    from api.routers import emergency

    _V1 = "/api/v1"

    application.include_router(
        emergency.router,
        prefix=_V1,
        tags=["emergency"],
        # require_admin dependency is declared on the endpoint itself (not here)
        # so the router remains importable without settings configured.
    )

    application.include_router(
        runs.router,
        prefix=_V1,
        tags=["runs"],
        dependencies=[Depends(require_api_key)],
    )

    application.include_router(
        circuit_breaker.router,
        prefix=_V1,
        tags=["circuit-breaker"],
        dependencies=[Depends(require_api_key)],
    )

    application.include_router(
        orders.router,
        prefix=_V1,
        tags=["orders"],
        dependencies=[Depends(require_api_key)],
    )

    application.include_router(
        portfolio.router,
        prefix=_V1,
        tags=["portfolio"],
        dependencies=[Depends(require_api_key)],
    )

    application.include_router(
        portfolio.summary_router,
        prefix=_V1,
        dependencies=[Depends(require_api_key)],
    )

    application.include_router(
        strategies.router,
        prefix=_V1,
        tags=["strategies"],
        dependencies=[Depends(require_api_key)],
    )

    application.include_router(
        ml.router,
        prefix=_V1,
        tags=["ml"],
        dependencies=[Depends(require_api_key)],
    )

    application.include_router(
        optimize.router,
        prefix=_V1,
        tags=["optimize"],
        dependencies=[Depends(require_api_key)],
    )

    application.include_router(
        learning.router,
        tags=["learning"],
        dependencies=[Depends(require_api_key)],
    )

    # S47-6 (Sprint 47): background-task health diagnostics.
    application.include_router(
        health_router_mod.router,
        prefix=_V1,
        tags=["health"],
        dependencies=[Depends(require_api_key)],
    )

    # Signals router — needs the API key (CF-97-96, D-118); read-only market data cache
    application.include_router(
        signals.router,
        prefix=_V1,
        dependencies=[Depends(require_api_key)],
    )


# ---------------------------------------------------------------------------
# Module-level app instance  -- used by uvicorn and test client
# ---------------------------------------------------------------------------
app = create_app()
