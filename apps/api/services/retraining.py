"""
apps/api/services/retraining.py
---------------------------------
RetrainingService — background asyncio.Task that monitors trade counts
and triggers automatic ML model retraining.

Sprint 23: Adaptive Learning MVP.

Architecture
------------
- RetrainingService is instantiated in the FastAPI lifespan when
  settings.ml_auto_retrain is True.
- _poll_loop() sleeps for check_interval_seconds, then queries the DB for
  distinct (symbol, timeframe) pairs from active ModelVersionORM records.
- For each pair, _check_and_retrain() counts trades since last_retrain_at
  and triggers _do_retrain() if the threshold is met.
- _do_retrain() fetches OHLCV via CCXT in a thread, queries trades,
  calls ModelTrainer.prepare_dataset_from_trades() + train() in a thread,
  validates accuracy, saves the model with a versioned filename, writes
  a ModelVersionORM row, and atomically writes the sidecar JSON file.
- Version pruning removes the oldest .joblib files and DB rows beyond
  ml_max_model_versions per (symbol, timeframe) pair.

Manual retrain
--------------
manual_retrain(symbol, timeframe) is callable from the API endpoint
(POST /api/v1/ml/retrain/{symbol}) and executes _do_retrain directly.

Thread safety
--------------
The _last_retrain_at dict is modified only inside _poll_loop / _do_retrain,
which are called sequentially within the single asyncio Task. No locks needed.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import structlog

from api.services import admission, egress_budget
from common.logging import exc_log_fields

__all__ = ["RetrainingService"]

logger = structlog.get_logger(__name__)

# Sentinel: beginning of time — all trades qualify on first run
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

# CF-97-79: the closed vocabulary of ``last_skip_reason`` (the health snapshot checks it again).
SKIP_KILL_SWITCH = "kill_switch_active"
SKIP_BUSY = "busy"
SKIP_POST_CLEAR_WAIT = "kill_switch_cleared_wait"
SKIP_REASONS = (SKIP_KILL_SWITCH, SKIP_BUSY, SKIP_POST_CLEAR_WAIT)

# Allow-list of run modes whose trades may become training labels.  Backtest
# (and optimize) trades are in-sample replays of the model's own history, so
# they must never feed retraining (WP2.2 SY-22-11).
TRAINING_RUN_MODES: tuple[str, ...] = ("paper", "live")


class RetrainingService:
    """Background asyncio.Task that monitors trade counts and triggers retraining."""

    def __init__(
        self,
        db_session_factory: Callable[[], Any],
        model_dir: str = "models/",
        check_interval_seconds: int = 3600,
        min_trades_for_retrain: int = 50,
        min_accuracy_threshold: float = 0.38,
        max_model_versions: int = 5,
        exchange_id: str = "binance",
        *,
        feature_schema_version: int = 2,
    ) -> None:
        self._db_session_factory = db_session_factory
        self._model_dir = Path(model_dir)
        self._check_interval_seconds = check_interval_seconds
        self._min_trades = min_trades_for_retrain
        self._min_accuracy = min_accuracy_threshold
        self._max_versions = max_model_versions
        self._exchange_id = exchange_id
        # QT-007 (Sprint 46): schema version for ModelTrainer construction;
        # default v2 (14 features).  Set to 1 to keep the legacy 10-feature
        # behaviour for backward compatibility.
        self._feature_schema_version = feature_schema_version
        self._log = logger.bind(component="retraining_service")
        self._task: asyncio.Task[None] | None = None
        # In-memory watermark: keyed by "{symbol}::{timeframe}"
        self._last_retrain_at: dict[str, datetime] = {}
        # CF-97-79: why the latest auto cycle did not retrain (None once one started), and the
        # two flags that give a cleared kill switch one poll of grace.  Both are learned only from
        # the refusal ``try_acquire`` already raises; nothing here asks the kill switch itself.
        self._last_skip_reason: str | None = None
        self._last_skip_at: datetime | None = None  # UTC time of the latest skip, any reason
        self._skipped_for_kill_switch = False  # a retrain was refused by the latch in this poll
        self._wait_after_clear = False  # the previous poll was refused by it: defer this poll

    # ------------------------------------------------------------------
    # S47-6 (Sprint 47): Public diagnostics surface for the
    # /api/v1/health/background endpoint.
    # ------------------------------------------------------------------

    @property
    def running(self) -> bool:
        """True iff the polling task is alive (not None and not done)."""
        return self._task is not None and not self._task.done()

    @property
    def min_trades_for_retrain(self) -> int:
        """Minimum trades threshold that triggers automatic retraining."""
        return self._min_trades

    @property
    def check_interval_seconds(self) -> int:
        """Poll interval in seconds."""
        return self._check_interval_seconds

    @property
    def last_retrain_at(self) -> datetime | None:
        """Latest completed retrain of this process, auto or manual; ``None`` before the first.

        In memory (lost on restart); it is the newest value of ``_last_retrain_at``, which is
        written only when a retrain finishes, never by a skip or a deferral.
        """
        return max(self._last_retrain_at.values(), default=None)

    @property
    def last_skip_reason(self) -> str | None:
        """Closed reason of the latest skipped auto cycle, ``None`` once a retrain started."""
        reason = self._last_skip_reason
        return reason if reason in SKIP_REASONS else None

    @property
    def last_skip_at(self) -> datetime | None:
        """UTC time of the latest skipped auto cycle, a grace deferral included; else ``None``."""
        return self._last_skip_at

    # ------------------------------------------------------------------ #
    # Lifecycle
    # ------------------------------------------------------------------ #

    async def start(self) -> None:
        """Create the background polling asyncio.Task."""
        if self._task is not None and not self._task.done():
            self._log.warning("retraining_service.already_running")
            return
        self._task = asyncio.create_task(
            self._poll_loop(), name="retraining_service_poll"
        )
        self._log.info(
            "retraining_service.started",
            interval_seconds=self._check_interval_seconds,
            min_trades=self._min_trades,
        )

    async def stop(self) -> None:
        """Cancel the background polling task and await its completion."""
        if self._task is None or self._task.done():
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._log.info("retraining_service.stopped")

    # ------------------------------------------------------------------ #
    # Poll loop
    # ------------------------------------------------------------------ #

    async def _poll_loop(self) -> None:
        """Main polling loop: sleep first, then check all (symbol, timeframe) pairs."""
        while True:
            try:
                await asyncio.sleep(self._check_interval_seconds)
            except asyncio.CancelledError:
                return

            self._log.debug("retraining_service.poll_tick")
            pairs = await self._get_active_symbol_timeframe_pairs()
            self._wait_after_clear = self._skipped_for_kill_switch  # one poll of grace (CF-97-79)
            self._skipped_for_kill_switch = False
            for symbol, timeframe in pairs:
                try:
                    await self._check_and_retrain(symbol, timeframe)
                except Exception as exc:
                    # Never abort the loop — log per-symbol errors and continue
                    self._log.error(
                        "retraining_service.check_failed",
                        symbol=symbol,
                        timeframe=timeframe,
                        **exc_log_fields(exc),
                    )
                    self._log.debug(
                        "retraining_service.check_failed.trace",
                        symbol=symbol,
                        timeframe=timeframe,
                        exc_info=exc,
                    )

    # ------------------------------------------------------------------ #
    # Active symbol/timeframe discovery
    # ------------------------------------------------------------------ #

    async def _get_active_symbol_timeframe_pairs(
        self,
    ) -> list[tuple[str, str]]:
        """Query DB for distinct (symbol, timeframe) pairs with is_active=True."""
        from sqlalchemy import select

        from api.db.models import ModelVersionORM

        async with self._db_session_factory() as session:
            result = await session.execute(
                select(ModelVersionORM.symbol, ModelVersionORM.timeframe)
                .where(ModelVersionORM.is_active.is_(True))
                .distinct()
            )
            rows = result.all()
        return [(row[0], row[1]) for row in rows]

    # ------------------------------------------------------------------ #
    # Trade-count check
    # ------------------------------------------------------------------ #

    async def _check_and_retrain(self, symbol: str, timeframe: str) -> None:
        """Count trades since last retrain; trigger retraining if threshold met."""
        from sqlalchemy import func, select

        from api.db.models import RunORM, TradeORM

        key = f"{symbol}::{timeframe}"
        last_at = self._last_retrain_at.get(key, _EPOCH)

        async with self._db_session_factory() as session:
            count_result = await session.execute(
                select(func.count())
                .select_from(TradeORM)
                .join(RunORM, RunORM.id == TradeORM.run_id)
                .where(
                    TradeORM.strategy_id == "model_strategy",
                    TradeORM.symbol == symbol,
                    TradeORM.exit_at > last_at,
                    RunORM.run_mode.in_(TRAINING_RUN_MODES),
                )
            )
            trade_count = count_result.scalar_one()

        self._log.debug(
            "retraining_service.trade_count",
            symbol=symbol,
            timeframe=timeframe,
            count=trade_count,
            threshold=self._min_trades,
            last_retrain_at=last_at.isoformat(),
        )

        if trade_count >= self._min_trades:
            self._log.info(
                "retraining_service.threshold_met",
                symbol=symbol,
                timeframe=timeframe,
                trade_count=trade_count,
            )
            # CF-97-03 (P7a): a busy server skips this cycle (never waits); the job holds the slot
            # until its pipeline ends, even if this loop is cancelled meanwhile.
            try:
                lease = admission.try_acquire("ml_retrain")
            except admission.KillSwitchRefused:  # CF-97-32: no new research while the switch is on
                self._skipped_for_kill_switch = True
                self._last_skip_reason = SKIP_KILL_SWITCH
                self._last_skip_at = datetime.now(tz=UTC)
                self._log.info(
                    "admission.skipped_kill_switch", kind="ml_retrain", code="kill_switch_active"
                )
                return
            except admission.AdmissionRefused:
                self._last_skip_reason = SKIP_BUSY
                self._last_skip_at = datetime.now(tz=UTC)
                self._log.info("admission.skipped_busy", symbol=symbol, timeframe=timeframe)
                return
            if self._wait_after_clear:  # first poll after a clear: no burst (CF-97-79)
                lease.release()  # nothing was started: the slot is handed straight back
                self._last_skip_reason = SKIP_POST_CLEAR_WAIT
                self._last_skip_at = datetime.now(tz=UTC)
                self._log.info(
                    "retraining_service.deferred_after_kill_switch",
                    symbol=symbol,
                    timeframe=timeframe,
                )
                return
            self._last_skip_reason = None
            job = asyncio.ensure_future(
                self._do_retrain(symbol=symbol, timeframe=timeframe, trigger="auto")
            )
            lease.bind_thread(job)
            try:
                await asyncio.shield(job)
            finally:
                lease.release()  # CF-97-26: the scheduler task's research flag is reset here

    # ------------------------------------------------------------------ #
    # Retraining pipeline
    # ------------------------------------------------------------------ #

    async def _do_retrain(
        self,
        symbol: str,
        timeframe: str,
        trigger: str = "auto",
    ) -> None:
        """Execute the full retraining pipeline for one (symbol, timeframe) pair.

        Steps
        -----
        1. Fetch OHLCV via synchronous CCXT in asyncio.to_thread (1000 bars).
        2. Query all closed model_strategy trades for the symbol from DB.
        3. Run prepare_dataset_from_trades + train in asyncio.to_thread.
        4. Validate accuracy >= min_accuracy_threshold.
        5. Save versioned .joblib file.
        6. Write ModelVersionORM row (deactivates old, activates new in one txn).
        7. Prune old versions beyond max_model_versions.
        8. Write sidecar JSON atomically.
        """
        self._log.info(
            "retraining_service.retrain_start",
            symbol=symbol,
            timeframe=timeframe,
            trigger=trigger,
        )

        # 1. Fetch OHLCV in thread
        try:
            ohlcv_df = await asyncio.to_thread(
                self._fetch_ohlcv_sync,
                symbol=symbol,
                timeframe=timeframe,
                bars=1000,
            )
        except Exception as exc:
            self._log.error(
                "retraining_service.ohlcv_fetch_failed",
                symbol=symbol,
                **exc_log_fields(exc),
            )
            self._log.debug(
                "retraining_service.ohlcv_fetch_failed.trace",
                symbol=symbol,
                exc_info=exc,
            )
            return

        # 2. Query trades from DB
        trade_dicts = await self._fetch_trade_dicts(symbol)
        if len(trade_dicts) < self._min_trades:
            self._log.warning(
                "retraining_service.insufficient_trades",
                symbol=symbol,
                count=len(trade_dicts),
                required=self._min_trades,
            )
            return

        # 3a. (QT-007f-2 Sprint 46) Fetch optional historical context series
        # for the v2 feature schema.  All fetches are BEST-EFFORT -- a failure
        # logs and degrades to None, which the v2 feature builder treats as
        # "no observed change" via neutral defaults.  Only runs when
        # feature_schema_version == 2 (skip the I/O on v1 trainers).
        fgi_series: Any | None = None
        btc_dom_series: Any | None = None
        if self._feature_schema_version == 2:
            try:
                from data.sentiment import (
                    get_global_client as _get_fgi_client,
                )
                _fgi_client = _get_fgi_client()
                if _fgi_client is not None:
                    fgi_series = await _fgi_client.get_history_as_series(limit=30)
            except Exception as exc:
                self._log.warning(
                    "retraining_service.fgi_history_fetch_failed",
                    **exc_log_fields(exc),
                )
                self._log.debug(
                    "retraining_service.fgi_history_fetch_failed.trace", exc_info=exc
                )
            try:
                from data.market_signals import (
                    get_global_client as _get_cg_client,
                )
                _cg_client = _get_cg_client()
                if _cg_client is not None:
                    btc_dom_series = await _cg_client.fetch_btc_dominance_history(
                        days=30,
                    )
            except Exception as exc:
                self._log.warning(
                    "retraining_service.btc_dom_history_fetch_failed",
                    **exc_log_fields(exc),
                )
                self._log.debug(
                    "retraining_service.btc_dom_history_fetch_failed.trace", exc_info=exc
                )

        # 3. Train in thread (scikit-learn is CPU-bound + synchronous)
        version_id = uuid.uuid4()
        version_suffix = version_id.hex[:8]

        try:
            metrics: dict[str, Any] = await asyncio.to_thread(
                self._train_sync,
                trade_dicts=trade_dicts,
                ohlcv_df=ohlcv_df,
                timeframe=timeframe,
                symbol=symbol,
                version_suffix=version_suffix,
                fgi_series=fgi_series,
                btc_dom_series=btc_dom_series,
            )
        except ValueError as exc:
            self._log.warning(
                "retraining_service.dataset_error",
                symbol=symbol,
                **exc_log_fields(exc),
            )
            self._log.debug(
                "retraining_service.dataset_error.trace",
                symbol=symbol,
                exc_info=exc,
            )
            return
        except Exception as exc:
            self._log.error(
                "retraining_service.train_failed",
                symbol=symbol,
                **exc_log_fields(exc),
            )
            self._log.debug(
                "retraining_service.train_failed.trace",
                symbol=symbol,
                exc_info=exc,
            )
            return

        accuracy: float = metrics["accuracy"]
        model_path: str = metrics["model_path"]
        n_trades: int = metrics["n_trades"]
        n_bars: int = metrics["n_bars"]

        # 4. Accuracy gate
        if accuracy < self._min_accuracy:
            self._log.warning(
                "retraining_service.accuracy_below_threshold",
                symbol=symbol,
                accuracy=accuracy,
                threshold=self._min_accuracy,
                model_path=model_path,
            )
            # Model saved to disk but not activated — useful for debugging
            return

        # 5. Register in DB (deactivate old, insert new, all in one transaction)
        mv = await self._register_model_version(
            version_id=version_id,
            symbol=symbol,
            timeframe=timeframe,
            accuracy=accuracy,
            n_trades_used=n_trades,
            n_bars_used=n_bars,
            model_path=model_path,
            trigger=trigger,
            extra=metrics.get("extra"),
        )

        # 6. Prune old versions
        await self._prune_old_versions(symbol=symbol, timeframe=timeframe)

        # 7. Write sidecar JSON atomically.
        # QT-007 (Sprint 46): use ModelTrainer.save_sidecar so the sidecar
        # includes ``schema_version`` and ``feature_names``.  ModelStrategy
        # reads both fields to dispatch to the correct feature builder.
        from data.ml_training import ModelTrainer
        _sidecar_trainer = ModelTrainer(
            model_dir=str(self._model_dir),
            feature_schema_version=self._feature_schema_version,
        )
        _sidecar_trainer.save_sidecar(
            symbol=symbol,
            version_id=str(mv.id),
            model_path=model_path,
            accuracy=accuracy,
        )

        # Update in-memory watermark
        key = f"{symbol}::{timeframe}"
        self._last_retrain_at[key] = datetime.now(tz=UTC)

        self._log.info(
            "retraining_service.retrain_complete",
            symbol=symbol,
            timeframe=timeframe,
            version_id=str(mv.id),
            accuracy=accuracy,
            n_trades=n_trades,
        )

    # ------------------------------------------------------------------ #
    # Synchronous helpers (run inside asyncio.to_thread)
    # ------------------------------------------------------------------ #

    def _fetch_ohlcv_sync(
        self,
        symbol: str,
        timeframe: str,
        bars: int,
    ) -> Any:
        """Fetch OHLCV via synchronous CCXT. Returns a pandas DataFrame."""
        import ccxt
        import pandas as pd

        exchange_cls = getattr(ccxt, self._exchange_id, None)
        if exchange_cls is None:
            raise ValueError(f"Exchange '{self._exchange_id}' not supported by ccxt")

        exc_instance = exchange_cls({"enableRateLimit": True})
        try:
            egress_budget.reserve_history_blocking(self._exchange_id)  # CF-97-03 P7b
            raw: list[list[Any]] = exc_instance.fetch_ohlcv(
                symbol=symbol,
                timeframe=timeframe,
                limit=bars,
            )
        finally:
            try:
                exc_instance.close()
            except Exception:
                pass

        if not raw:
            raise ValueError(f"No OHLCV data returned for {symbol}")

        df = pd.DataFrame(
            raw,
            columns=["timestamp", "open", "high", "low", "close", "volume"],
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("timestamp")
        df = df.astype(
            {"open": float, "high": float, "low": float, "close": float, "volume": float}
        )
        return df

    def _train_sync(
        self,
        trade_dicts: list[dict[str, Any]],
        ohlcv_df: Any,
        timeframe: str,
        symbol: str,
        version_suffix: str,
        fgi_series: Any | None = None,
        btc_dom_series: Any | None = None,
    ) -> dict[str, Any]:
        """Synchronous training pipeline. Runs in asyncio.to_thread.

        QT-007 (Sprint 46): now constructs ``ModelTrainer`` with the
        retraining service's configured ``feature_schema_version`` and
        passes ``fgi_series`` + ``btc_dom_series`` through to the
        prepare-dataset call so v2 trainers populate the new context
        features.  v1 trainers ignore the optional kwargs with a
        structured WARNING log (see ModelTrainer._build_features_for_schema).
        """
        from data.ml_training import ModelTrainer

        trainer = ModelTrainer(
            model_dir=str(self._model_dir),
            feature_schema_version=self._feature_schema_version,
        )
        X, y = trainer.prepare_dataset_from_trades(
            trades=trade_dicts,
            ohlcv_df=ohlcv_df,
            timeframe=timeframe,
            fgi_series=fgi_series,
            btc_dom_series=btc_dom_series,
        )
        metrics = trainer.train(X, y)
        model_path = trainer.save_model(symbol=symbol, version_suffix=version_suffix)

        return {
            "accuracy": metrics["accuracy"],
            "model_path": str(model_path),
            "n_trades": len(trade_dicts),
            "n_bars": len(ohlcv_df),
            "extra": {
                "feature_importances": metrics.get("feature_importances", {}),
                "classification_report": metrics.get("classification_report", {}),
                "train_samples": metrics.get("train_samples"),
                "test_samples": metrics.get("test_samples"),
                "feature_schema_version": metrics.get("feature_schema_version"),
                "feature_names": metrics.get("feature_names"),
            },
        }

    # ------------------------------------------------------------------ #
    # DB helpers
    # ------------------------------------------------------------------ #

    async def _fetch_trade_dicts(self, symbol: str) -> list[dict[str, Any]]:
        """Query closed paper/live model_strategy trades for the symbol as dicts."""
        from sqlalchemy import select

        from api.db.models import RunORM, TradeORM

        async with self._db_session_factory() as session:
            result = await session.execute(
                select(
                    TradeORM.side,
                    TradeORM.realised_pnl,
                    TradeORM.entry_price,
                    TradeORM.quantity,
                    TradeORM.entry_at,
                )
                .join(RunORM, RunORM.id == TradeORM.run_id)
                .where(
                    TradeORM.strategy_id == "model_strategy",
                    TradeORM.symbol == symbol,
                    RunORM.run_mode.in_(TRAINING_RUN_MODES),
                )
                .order_by(TradeORM.entry_at)
            )
            rows = result.all()

        return [
            {
                "side": row[0],
                "realised_pnl": row[1],
                "entry_price": row[2],
                "quantity": row[3],
                "entry_at": row[4],
            }
            for row in rows
        ]

    async def _register_model_version(
        self,
        version_id: uuid.UUID,
        symbol: str,
        timeframe: str,
        accuracy: float,
        n_trades_used: int,
        n_bars_used: int,
        model_path: str,
        trigger: str,
        extra: dict[str, Any] | None,
    ) -> Any:
        """Deactivate existing active model, then INSERT new active model version."""
        from sqlalchemy import select, update

        from api.db.models import ModelVersionORM

        now = datetime.now(tz=UTC)

        async with self._db_session_factory() as session:
            async with session.begin():
                # Deactivate all currently active models for this symbol+timeframe
                await session.execute(
                    update(ModelVersionORM)
                    .where(
                        ModelVersionORM.symbol == symbol,
                        ModelVersionORM.timeframe == timeframe,
                        ModelVersionORM.is_active.is_(True),
                    )
                    .values(is_active=False)
                )

                # Insert new active version
                new_mv = ModelVersionORM(
                    id=version_id,
                    symbol=symbol,
                    timeframe=timeframe,
                    trained_at=now,
                    accuracy=accuracy,
                    n_trades_used=n_trades_used,
                    n_bars_used=n_bars_used,
                    label_method="trade_outcome",
                    model_path=model_path,
                    is_active=True,
                    trigger=trigger,
                    extra=extra,
                )
                session.add(new_mv)

            # Refresh outside begin block to get server defaults
            await session.refresh(new_mv)

        return new_mv

    async def _prune_old_versions(self, symbol: str, timeframe: str) -> None:
        """Delete .joblib files and DB rows for versions beyond max_model_versions."""
        from sqlalchemy import delete, select

        from api.db.models import ModelVersionORM

        async with self._db_session_factory() as session:
            result = await session.execute(
                select(ModelVersionORM)
                .where(
                    ModelVersionORM.symbol == symbol,
                    ModelVersionORM.timeframe == timeframe,
                )
                .order_by(ModelVersionORM.trained_at.desc())
            )
            all_versions: list[ModelVersionORM] = list(result.scalars().all())

        if len(all_versions) <= self._max_versions:
            return

        to_prune = all_versions[self._max_versions:]
        for mv in to_prune:
            if mv.is_active:
                # Safety: never delete the active model
                continue
            # Delete .joblib file from disk
            model_file = Path(mv.model_path)
            if model_file.exists():
                try:
                    model_file.unlink()
                    self._log.info(
                        "retraining_service.model_file_deleted",
                        path=str(model_file),
                    )
                except OSError as exc:
                    self._log.warning(
                        "retraining_service.model_file_delete_failed",
                        path=str(model_file),
                        **exc_log_fields(exc),
                    )
                    self._log.debug(
                        "retraining_service.model_file_delete_failed.trace",
                        path=str(model_file),
                        exc_info=exc,
                    )
            # Delete DB row
            async with self._db_session_factory() as session:
                async with session.begin():
                    await session.execute(
                        delete(ModelVersionORM).where(ModelVersionORM.id == mv.id)
                    )
            self._log.info(
                "retraining_service.version_pruned",
                version_id=str(mv.id),
                symbol=symbol,
                timeframe=timeframe,
            )

    # ------------------------------------------------------------------ #
    # Sidecar JSON (hot-swap mechanism)
    # ------------------------------------------------------------------ #

    def _write_active_sidecar(
        self,
        symbol: str,
        version_id: str,
        model_path: str,
        accuracy: float,
    ) -> None:
        """Atomically write the active model sidecar JSON file.

        .. deprecated:: Sprint 46 (QT-007f-2)
           Use :meth:`ModelTrainer.save_sidecar` instead, which writes the
           v2 sidecar schema including ``schema_version`` and
           ``feature_names``.  This method is retained only for
           backward compatibility with any external caller; the main
           retraining flow now uses ``trainer.save_sidecar`` directly.

        File: models/{safe_symbol}_active.json
        """
        self._model_dir.mkdir(parents=True, exist_ok=True)
        safe_symbol = symbol.replace("/", "_").replace(" ", "_").lower()
        sidecar_path = self._model_dir / f"{safe_symbol}_active.json"
        tmp_path = self._model_dir / f"{safe_symbol}_active.json.tmp"

        payload = {
            "version_id": version_id,
            "model_path": model_path,
            "accuracy": accuracy,
            "trained_at": datetime.now(tz=UTC).isoformat(),
        }
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, sidecar_path)

        self._log.info(
            "retraining_service.sidecar_written",
            symbol=symbol,
            sidecar_path=str(sidecar_path),
            version_id=version_id,
        )

    # ------------------------------------------------------------------ #
    # Public API: manual retrain
    # ------------------------------------------------------------------ #

    async def manual_retrain(self, symbol: str, timeframe: str) -> None:
        """Trigger an immediate retraining cycle for the given symbol/timeframe.

        Called by POST /api/v1/ml/retrain/{symbol} API endpoint.
        Runs the full pipeline synchronously (from caller's perspective —
        still uses asyncio.to_thread internally for CPU-bound work).

        Raises
        ------
        ValueError
            If there are insufficient trades to build a training dataset.
        RuntimeError
            If OHLCV fetching or training fails.
        """
        await self._do_retrain(symbol=symbol, timeframe=timeframe, trigger="manual")
