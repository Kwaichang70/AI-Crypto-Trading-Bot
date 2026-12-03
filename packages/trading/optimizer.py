"""
packages/trading/optimizer.py
------------------------------
Parameter optimization via grid search over strategy parameter space.

Generates all combinations from a parameter grid, runs a BacktestRunner
for each, and returns ranked results by a chosen performance metric.

Design principles:
- Data is fetched ONCE externally and passed in (no redundant exchange calls)
- Sequential execution (no parallelism for MVP)
- Hard cap on max_combinations to prevent combinatorial explosion
- Strategy-agnostic: works with any BaseStrategy subclass
"""

from __future__ import annotations

import asyncio
import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, cast

import statistics

import structlog

from common.models import OHLCVBar
from common.types import TimeFrame
from data.bar_alignment import (
    DEFAULT_ALIGNMENT_TOLERANCE,
    AlignmentReport,
    AlignmentTolerance,
    BarAlignmentError,
    Step,
    align_bars,
    check_alignment,
    fold_check,
)
from trading.backtest import (
    BacktestRunner,
    record_bar_alignment,
    record_bar_alignment_outcome,
)
from trading.costs import CostProfile, default_cost_profile
from trading.exit_config import policy_cost_model, validate_param_grid_exit_config
from trading.metrics import BacktestResult
from trading.mtf_signals import (
    BacktestSignalSource,
    MtfContextReport,
    check_backtest_source,
    select_mtf_signals,
)
from trading.safety import BACKTEST_CIRCUIT_BREAKER_DEFAULT
from trading.strategy import BaseStrategy
from trading.strategy_engine import (
    _TIMEFRAME_SECONDS,
)
from trading.walk_forward import (
    WalkForwardFold,
    WalkForwardValidator,
    deflated_sharpe_ratio,
)

__all__ = ["ParameterOptimizer", "OptimizationResult", "OptimizationEntry"]

logger = structlog.get_logger(__name__)

# Metrics where lower is better (rank ascending)
_ASCENDING_METRICS: frozenset[str] = frozenset({"max_drawdown_pct"})

# All supported ranking metrics
SUPPORTED_METRICS: frozenset[str] = frozenset({
    "sharpe_ratio",
    "sortino_ratio",
    "calmar_ratio",
    "total_return_pct",
    "cagr",
    "profit_factor",
    "win_rate",
    "max_drawdown_pct",
})

DEFAULT_MAX_COMBINATIONS: int = 500

#: Closed outcome of an optimisation stopped between two combinations (CF-97-76).
ABORTED_KILL_SWITCH: str = "aborted_kill_switch"


class OptimizationAborted(Exception):
    """The run was stopped between two combinations; nothing partial is ever returned."""

    code: str = ABORTED_KILL_SWITCH


@dataclass(frozen=True)
class OptimizationEntry:
    """One parameter combination and its backtest result.

    When walk-forward validation is enabled the ``metrics`` dict carries
    out-of-sample aggregates — mean/median Sharpe across test folds,
    in-sample Sharpe for comparison, and per-fold metric vectors under
    ``_per_fold``.  Ranking uses ``oos_<metric>`` keys so the best
    combination is the one with the strongest OOS signal, not the
    headline in-sample curve.
    """

    rank: int
    params: dict[str, Any]
    metrics: dict[str, float | None]


@dataclass(frozen=True)
class OptimizationResult:
    """Complete optimization run output.

    Additional fields (present only when walk_forward=True):
        ``deflated_sharpe``  Sprint 41 QT-004 — observed-best Sharpe minus
                             the expected-maximum haircut over N trials.
                             Subtract this from the raw best Sharpe to
                             quantify multiple-testing bias.
        ``num_folds``        Number of walk-forward folds used.
    """

    strategy_name: str
    symbols: list[str]
    timeframe: str
    rank_by: str
    total_combinations: int
    completed_combinations: int
    failed_combinations: int
    elapsed_seconds: float
    entries: list[OptimizationEntry]
    walk_forward: bool = False
    num_folds: int = 0
    deflated_sharpe: float | None = None
    #: WP2.1: the ONE cost profile every combination was simulated with.
    cost_profile: CostProfile | None = None


class ParameterOptimizer:
    """
    Grid search optimizer over strategy parameter space.

    Parameters
    ----------
    strategy_cls :
        Strategy class to instantiate for each combination.
    symbols :
        Trading pairs.
    timeframe :
        Candle timeframe.
    param_grid :
        Parameter name -> list of values to search.
        Example: {"fast_period": [5, 10, 20], "slow_period": [30, 50, 100]}
    initial_capital :
        Starting cash. Default 10000.
    rank_by :
        Metric name to rank results by. Default "sharpe_ratio".
    top_n :
        Number of top results to return. Default 10.
    max_combinations :
        Hard cap on total combinations. Default 500.
    cost_profile :
        WP2.1: the ONE ``CostProfile`` handed to every combination's
        ``BacktestRunner`` (never a per-combination bps).  ``None`` -> the
        current default profile.
    enable_circuit_breaker :
        WP2.1c (SY-21-13, GAP-05): forwarded to every combination's
        ``BacktestRunner``.  Default ``True``; ``False`` reproduces the pre-WP2.1c
        (no breaker) optimizer exactly.
    alignment_tolerance :
        WP2.3 (SY-23-03): tests and scripts only (never an API field).
        ``None`` -> ``DEFAULT_ALIGNMENT_TOLERANCE``.
    mtf_signals :
        WP2.4 (SY-24-05, T-24): the point-in-time signal source (scripts and tests; never
        an API field in Phase A).  ``None`` -> ``UNAVAILABLE``: results equal the pre-P2
        ones.  Selected ONCE per ``run`` over the whole aligned window: every timeline
        step ``k`` in ``[0, N)`` is a decision (warm-up 0), because the warm-up depends on
        each combination.  This is a superset of every combination's trading decisions
        ``[W_c, N)``.  It is PIT-safe (every served value is still ``asof(close_i)``; never
        look-ahead) but NOT monotone.  When coverage holes are early (a late-starting
        series, the QD-14 case), a field fails toward OFF.  With interior holes, a field
        can be ON although its hole share in a combination's trading window exceeds 1%,
        bounded by ``floor(0.01 * N) / (N - W_c)``.  So an optimize run's statuses can
        differ from a single ``BacktestRunner`` run of the same combination on the same
        data, in either direction.  Every combination and walk-forward fold then shares
        the SAME immutable selected source, and the inner runners skip coverage.  The
        consumed fields are the strategy CLASS's ``consumes_mtf_signals``.
    stop_when :
        CF-97-76: polled once before each combination (right after the loop's yield to the
        event loop).  When it returns true the run raises ``OptimizationAborted`` instead
        of returning: no partial result is built, ranked or returned.  ``None`` (scripts,
        tests) never stops.  The API passes ``kill_switch.is_active``, which is fail-closed.
    """

    def __init__(
        self,
        strategy_cls: type[BaseStrategy],
        symbols: list[str],
        timeframe: TimeFrame,
        param_grid: dict[str, list[Any]],
        initial_capital: Decimal = Decimal("10000"),
        rank_by: str = "sharpe_ratio",
        top_n: int = 10,
        max_combinations: int = DEFAULT_MAX_COMBINATIONS,
        cost_profile: CostProfile | None = None,
        walk_forward: bool = False,
        walk_forward_folds: int = 4,
        walk_forward_train_fraction: float = 0.7,
        walk_forward_mode: str = "expanding",
        enable_circuit_breaker: bool = BACKTEST_CIRCUIT_BREAKER_DEFAULT,
        alignment_tolerance: AlignmentTolerance | None = None,
        mtf_signals: BacktestSignalSource | None = None,
        stop_when: Callable[[], bool] | None = None,
    ) -> None:
        check_backtest_source(mtf_signals)  # CF-P1-01: type name only in the message
        if not param_grid:
            raise ValueError("param_grid must contain at least one parameter")
        if rank_by not in SUPPORTED_METRICS:
            raise ValueError(
                f"Unsupported rank_by metric: {rank_by!r}. "
                f"Supported: {sorted(SUPPORTED_METRICS)}"
            )
        if top_n < 1:
            raise ValueError(f"top_n must be >= 1, got {top_n}")
        if max_combinations < 1:
            raise ValueError(f"max_combinations must be >= 1, got {max_combinations}")
        if walk_forward and walk_forward_mode not in ("expanding", "rolling"):
            raise ValueError(
                "walk_forward_mode must be 'expanding' or 'rolling', "
                f"got {walk_forward_mode!r}"
            )

        self._strategy_cls = strategy_cls
        self._symbols = list(symbols)
        self._timeframe = timeframe
        self._param_grid = param_grid
        self._initial_capital = initial_capital
        self._rank_by = rank_by
        self._top_n = top_n
        self._max_combinations = max_combinations
        self._cost_profile: CostProfile = (
            cost_profile if cost_profile is not None else default_cost_profile()
        )
        self._enable_circuit_breaker: bool = enable_circuit_breaker
        self._alignment_tolerance: AlignmentTolerance = (
            alignment_tolerance if alignment_tolerance is not None else DEFAULT_ALIGNMENT_TOLERANCE
        )
        self._last_alignment: AlignmentReport | None = None
        self._mtf_signals: BacktestSignalSource | None = mtf_signals
        self._mtf_selected: BacktestSignalSource | None = None
        self._last_mtf_context: MtfContextReport | None = None
        self._walk_forward = walk_forward
        self._walk_forward_folds = walk_forward_folds
        self._walk_forward_train_fraction = walk_forward_train_fraction
        self._walk_forward_mode = walk_forward_mode
        self._stop_when = stop_when

        # Pre-compute combinations and validate count
        self._param_names = list(param_grid.keys())
        self._param_values = list(param_grid.values())
        self._combinations = list(itertools.product(*self._param_values))
        if len(self._combinations) > max_combinations:
            raise ValueError(
                f"Parameter grid produces {len(self._combinations)} combinations, "
                f"exceeding max_combinations={max_combinations}. "
                f"Reduce the grid or increase max_combinations."
            )

        # WP1.3a (SY-13a-17): defence in depth -- the router already
        # pre-validates the whole grid before the bar fetch; this covers any
        # caller that builds a ``ParameterOptimizer`` directly (a script,
        # or a future non-HTTP caller).
        # WP2.1 (SY-21-06): validated at the policy basis of the run's profile,
        # exactly like the router, so API pass => engine pass.
        validate_param_grid_exit_config(
            self._strategy_cls, param_grid, cost=policy_cost_model(self._cost_profile)
        )

        self._log = structlog.get_logger(__name__).bind(
            component="parameter_optimizer",
            strategy=strategy_cls.__name__,
            total_combinations=len(self._combinations),
        )

    @property
    def circuit_breaker_enabled(self) -> bool:
        """Whether every combination's runner builds a circuit breaker (WP2.1c)."""
        return self._enable_circuit_breaker

    @property
    def last_alignment(self) -> AlignmentReport | None:
        """The WP2.3 alignment report of the most recent ``run`` (even a rejected one).

        ``None`` until the run has aligned (reset at every ``run`` entry).  It is computed
        with warmup 0 (the warmup depends on each combination's strategy parameters), so
        ``holes_in_warmup`` / ``holes_in_trading`` are diagnostic only.  Compare runs by
        ``presence_digest``, not by ``fingerprint``: the fingerprint differs from a
        runner report on identical data because of that warmup.
        """
        return self._last_alignment

    @property
    def last_mtf_context(self) -> MtfContextReport | None:
        """The WP2.4 MTF-context report of the most recent ``run`` (one per run).

        ``None`` until the run has selected its source (reset at every ``run`` entry).
        """
        return self._last_mtf_context

    @property
    def total_combinations(self) -> int:
        """Total number of parameter combinations to evaluate."""
        return len(self._combinations)

    def _abort_if_requested(self, idx: int, completed: int) -> None:
        """Raise ``OptimizationAborted`` before combination ``idx`` when ``stop_when`` says so."""
        if self._stop_when is not None and self._stop_when():
            self._log.warning(
                "optimizer.aborted",
                reason=ABORTED_KILL_SWITCH,
                next_index=idx + 1,
                completed=completed,
            )
            raise OptimizationAborted

    async def run(
        self,
        bars_by_symbol: dict[str, list[OHLCVBar]],
        *,
        requested_window: tuple[datetime, datetime] | None = None,
    ) -> OptimizationResult:
        """
        Execute the grid search.

        Parameters
        ----------
        bars_by_symbol :
            Pre-fetched OHLCV bars keyed by symbol. Reused for every
            combination -- never re-fetched.
        requested_window :
            WP2.3 (SY-23-14): the requested ``[start, end)`` of bar open times.
            Given: the tolerance is enforced even for one symbol (SY-23-05).

        Returns
        -------
        OptimizationResult
            Ranked results with top N entries.  When ``walk_forward=True``,
            ranking is by out-of-sample metric and the result carries a
            Deflated Sharpe ratio so callers can gauge the multiple-
            testing bias eaten by the grid search.

        Raises
        ------
        BarAlignmentError
            WP2.3 (SY-23-18): the bars are aligned and checked ONCE, before any
            combination (for walk-forward including every test-fold window).  It
            is never swallowed into ``failed_combinations``.
        PitError
            WP2.4 (CF-P1-01): with a ``PitSignals`` source and a consuming strategy, a
            naive bar timestamp (``pit_naive_time``) or an unknown consumed field
            (``pit_unknown_series``).  Raised by the ONE selection before any combination
            and never swallowed into ``failed_combinations``.  A ``ValueError``.
        ValueError
            WP2.4: ``mtf_signals`` is a ``BacktestSignalSource`` subclass other than
            ``UnavailableSignals`` / ``PitSignals`` (type name only).  Raised before any
            combination.
        """
        self._last_alignment = None  # WP2.3 CR-04: no stale report from an earlier run
        self._last_mtf_context = None  # WP2.4: same rule
        self._mtf_selected = None
        self._log.info(
            "optimizer.starting",
            combinations=len(self._combinations),
            rank_by=self._rank_by,
            walk_forward=self._walk_forward,
        )
        start_time = time.monotonic()

        aligned_bars, folds, timeline = self._align_once(bars_by_symbol, requested_window)
        self._select_mtf(aligned_bars, timeline)  # once per run, before any combination (T-24)

        if self._walk_forward:
            result = await self._run_walk_forward(aligned_bars, start_time, folds=folds)
        else:
            result = await self._run_in_sample(aligned_bars, start_time)

        self._log.info(
            "optimizer.complete",
            completed=result.completed_combinations,
            failed=result.failed_combinations,
            elapsed_seconds=result.elapsed_seconds,
            walk_forward=result.walk_forward,
            deflated_sharpe=result.deflated_sharpe,
            best_metric=(
                result.entries[0].metrics.get(self._rank_by)
                if result.entries
                else None
            ),
        )
        return result

    # ------------------------------------------------------------------
    # WP2.3 alignment: once per run, before any combination (SY-23-18)
    # ------------------------------------------------------------------

    def _align_once(
        self,
        bars_by_symbol: dict[str, list[OHLCVBar]],
        requested_window: tuple[datetime, datetime] | None,
    ) -> tuple[dict[str, list[OHLCVBar]], list[WalkForwardFold] | None, tuple[Step, ...]]:
        """Align, record and check the whole run (and every test fold) exactly once.

        Returns the aligned (trimmed) bars every inner runner receives with
        ``record_alignment=False`` (so telemetry and the tolerance check never
        multiply by combinations x folds) and the walk-forward folds.
        ``BarAlignmentError`` is recorded once and re-raised.
        """
        tf = self._timeframe
        try:
            tf_s = _TIMEFRAME_SECONDS[tf]
        except KeyError:
            raise ValueError("unsupported timeframe for bar alignment") from None
        aligned = align_bars(
            bars_by_symbol,
            self._symbols,
            tf_s,
            window=requested_window,
            tolerance=self._alignment_tolerance,
        )
        report = aligned.report
        self._last_alignment = report
        enforce = len(set(self._symbols)) > 1 or requested_window is not None
        record_bar_alignment(report, timeframe=tf.value, enforced=enforce, log=self._log)
        folds: list[WalkForwardFold] | None = None
        try:
            if enforce:
                check_alignment(report)
            if self._walk_forward:
                folds = self._split_and_check_folds(aligned.bars_by_symbol, tf_s, enforce)
        except BarAlignmentError as exc:
            record_bar_alignment_outcome(report, log=self._log, rejected=exc)
            raise
        except ValueError:
            # WP2.3 CR-03: the fold SPLIT failed (too few bars, a window without a
            # full row), after the whole-run check passed.  This is not an alignment
            # rejection (no closed ``reason`` code), and the closed outcome set
            # {ok, ok_with_gaps, rejected} has no "split failed" value, so none is
            # invented: the run is still counted once, with the verdict of the
            # alignment that passed, and the ValueError propagates unchanged.
            record_bar_alignment_outcome(report, log=self._log)
            raise
        record_bar_alignment_outcome(report, log=self._log)
        return aligned.bars_by_symbol, folds, aligned.timeline

    def _select_mtf(
        self, bars_by_symbol: dict[str, list[OHLCVBar]], timeline: tuple[Step, ...]
    ) -> None:
        """WP2.4: choose the run's ONE signal source and report (a bad input raises here).

        Runs outside the per-combination ``try`` (which swallows failures into
        ``failed_combinations``), so a naive timestamp or a bad source fails the whole run
        before any combination starts.  The decision of a step is computed from the BARS like
        the engine's ``close_i`` (latest present bar timestamp + one timeframe): the timeline
        stamps are always aware and would hide a naive bar.
        """
        step = timedelta(seconds=_TIMEFRAME_SECONDS[self._timeframe])
        self._mtf_selected, self._last_mtf_context = select_mtf_signals(
            self._mtf_signals,
            (
                max(bars_by_symbol[sym][idx].timestamp for sym, idx in item.present) + step
                for item in timeline
            ),
            self._strategy_cls.consumes_mtf_signals,
        )

    def _split_and_check_folds(
        self,
        bars_by_symbol: dict[str, list[OHLCVBar]],
        tf_s: int,
        enforce: bool,
    ) -> list[WalkForwardFold]:
        """Split in time and check every TEST window ``[start, end)`` (SY-23-17).

        The window of a fold is the timeline interval its test slice covers: the
        open time of its first bar up to (exclusive) one timeframe after its last
        bar (QA-07), so absent slots inside it are counted as missing.
        """
        validator = WalkForwardValidator(
            num_folds=self._walk_forward_folds,
            train_fraction=self._walk_forward_train_fraction,
            mode=cast("Any", self._walk_forward_mode),
        )
        folds = validator.split(bars_by_symbol)
        lead = self._symbols[0]
        windows = [
            (
                f.test_bars[lead][0].timestamp,
                f.test_bars[lead][-1].timestamp + timedelta(seconds=tf_s),
            )
            for f in folds
        ]
        try:
            fold_check(
                bars_by_symbol,
                self._symbols,
                tf_s,
                windows,
                tolerance=self._alignment_tolerance,
            )
        except BarAlignmentError:
            if enforce:
                raise
            # Single symbol without a requested window: report-only (SY-23-05).
            self._log.warning("optimizer.fold_alignment_report_only", folds=len(folds))
        return folds

    # ------------------------------------------------------------------
    # In-sample path (legacy default; preserved behavior)
    # ------------------------------------------------------------------

    async def _run_in_sample(
        self,
        bars_by_symbol: dict[str, list[OHLCVBar]],
        start_time: float,
    ) -> OptimizationResult:
        results: list[tuple[dict[str, Any], dict[str, float | None]]] = []
        failed = 0

        for idx, combo_values in enumerate(self._combinations):
            await asyncio.sleep(0)
            self._abort_if_requested(idx, len(results))  # outside the try: never a failed combo
            combo_params = dict(zip(self._param_names, combo_values))

            self._log.debug(
                "optimizer.running_combination",
                index=idx + 1,
                total=len(self._combinations),
                params=combo_params,
            )

            try:
                result = await self._run_single_backtest(
                    combo_params=combo_params,
                    strategy_id=f"opt-{idx}",
                    bars_by_symbol=bars_by_symbol,
                )
                metrics = self._extract_metrics(result)
                results.append((combo_params, metrics))

            except BarAlignmentError:
                # WP2.3 (SY-23-08/18): a data error is never a failed combination.
                raise
            except Exception:
                self._log.warning(
                    "optimizer.combination_failed",
                    index=idx + 1,
                    params=combo_params,
                    exc_info=True,
                )
                failed += 1

        reverse = self._rank_by not in _ASCENDING_METRICS

        def _in_sample_sort_key(r: tuple[dict[str, Any], dict[str, float | None]]) -> float:
            v = r[1].get(self._rank_by)
            return float(v) if v is not None else float("-inf")

        results.sort(key=_in_sample_sort_key, reverse=reverse)

        entries = [
            OptimizationEntry(rank=i + 1, params=params, metrics=metrics)
            for i, (params, metrics) in enumerate(results[: self._top_n])
        ]

        elapsed = time.monotonic() - start_time
        return OptimizationResult(
            strategy_name=self._strategy_cls.__name__,
            symbols=self._symbols,
            timeframe=self._timeframe.value,
            rank_by=self._rank_by,
            total_combinations=len(self._combinations),
            completed_combinations=len(results),
            failed_combinations=failed,
            elapsed_seconds=round(elapsed, 2),
            entries=entries,
            walk_forward=False,
            num_folds=0,
            deflated_sharpe=None,
            cost_profile=self._cost_profile,
        )

    # ------------------------------------------------------------------
    # Walk-forward path (Sprint 41 QT-004)
    # ------------------------------------------------------------------

    async def _run_walk_forward(
        self,
        bars_by_symbol: dict[str, list[OHLCVBar]],
        start_time: float,
        *,
        folds: list[WalkForwardFold] | None = None,
    ) -> OptimizationResult:
        if folds is None:  # direct caller: split (the fold check is run()'s job)
            folds = WalkForwardValidator(
                num_folds=self._walk_forward_folds,
                train_fraction=self._walk_forward_train_fraction,
                mode=cast("Any", self._walk_forward_mode),
            ).split(bars_by_symbol)

        self._log.info(
            "optimizer.walk_forward_splits",
            num_folds=len(folds),
            mode=self._walk_forward_mode,
            train_fraction=self._walk_forward_train_fraction,
        )

        # For each combination run every fold's TEST window and aggregate
        # the resulting metrics.  The in-sample pass uses the full dataset
        # so callers can contrast overfit vs OOS Sharpe directly.
        results: list[tuple[dict[str, Any], dict[str, float | None]]] = []
        failed = 0

        for idx, combo_values in enumerate(self._combinations):
            await asyncio.sleep(0)
            self._abort_if_requested(idx, len(results))  # outside the try: never a failed combo
            combo_params = dict(zip(self._param_names, combo_values))

            try:
                # In-sample reference run (full series)
                is_result = await self._run_single_backtest(
                    combo_params=combo_params,
                    strategy_id=f"opt-{idx}-is",
                    bars_by_symbol=bars_by_symbol,
                )
                is_metrics = self._extract_metrics(is_result)

                # Out-of-sample per-fold runs
                fold_sharpes: list[float] = []
                fold_returns: list[float] = []
                fold_drawdowns: list[float] = []
                for fold in folds:
                    await asyncio.sleep(0)
                    fold_result = await self._run_single_backtest(
                        combo_params=combo_params,
                        strategy_id=f"opt-{idx}-fold{fold.index}",
                        bars_by_symbol=fold.test_bars,
                    )
                    fold_sharpes.append(fold_result.sharpe_ratio)
                    fold_returns.append(fold_result.total_return_pct)
                    fold_drawdowns.append(fold_result.max_drawdown_pct)

                # Aggregate OOS metrics — median is used as the primary OOS
                # summary because one-off catastrophic folds (rare market
                # shock inside a single test window) should not dominate
                # ranking.  Mean is reported alongside for context.
                oos_sharpe_median = statistics.median(fold_sharpes)
                oos_sharpe_mean = statistics.mean(fold_sharpes)
                oos_return_mean = statistics.mean(fold_returns)
                oos_drawdown_worst = max(fold_drawdowns)

                metrics = dict(is_metrics)
                metrics["is_sharpe_ratio"] = is_result.sharpe_ratio
                metrics["oos_sharpe_median"] = oos_sharpe_median
                metrics["oos_sharpe_mean"] = oos_sharpe_mean
                metrics["oos_return_pct_mean"] = oos_return_mean
                metrics["oos_max_drawdown_pct_worst"] = oos_drawdown_worst
                # Convenience alias — ranking reads ``oos_{rank_by}`` when
                # walk-forward is on; keep ``oos_sharpe_ratio`` populated to
                # align with the default rank_by="sharpe_ratio" setting.
                metrics["oos_sharpe_ratio"] = oos_sharpe_median

                results.append((combo_params, metrics))

            except BarAlignmentError:
                raise
            except Exception:
                self._log.warning(
                    "optimizer.walk_forward_combination_failed",
                    index=idx + 1,
                    params=combo_params,
                    exc_info=True,
                )
                failed += 1

        # Rank by OOS variant of rank_by (falls back to IS metric when
        # the OOS alias is missing, e.g. rank_by metrics not yet mirrored).
        oos_rank_key = f"oos_{self._rank_by}"
        reverse = self._rank_by not in _ASCENDING_METRICS

        def _walk_forward_sort_key(r: tuple[dict[str, Any], dict[str, float | None]]) -> float:
            oos_v = r[1].get(oos_rank_key)
            if oos_v is not None:
                return float(oos_v)
            is_v = r[1].get(self._rank_by)
            return float(is_v) if is_v is not None else float("-inf")

        results.sort(key=_walk_forward_sort_key, reverse=reverse)

        entries = [
            OptimizationEntry(rank=i + 1, params=params, metrics=metrics)
            for i, (params, metrics) in enumerate(results[: self._top_n])
        ]

        # Deflated Sharpe across all completed trials (based on OOS medians)
        dsr: float | None = None
        if results:
            # oos_sharpe_ratio is always a real float (set from statistics.median
            # of fold_sharpes:list[float]); default 0.0 handles absent key only.
            trial_sharpes_raw = [m.get("oos_sharpe_ratio", 0.0) for _, m in results]
            trial_sharpes = [float(v) if v is not None else 0.0 for v in trial_sharpes_raw]
            if len(trial_sharpes) >= 2:
                sharpe_std = statistics.stdev(trial_sharpes)
                best_sharpe = max(trial_sharpes)
                dsr = deflated_sharpe_ratio(
                    observed_sharpe=best_sharpe,
                    sharpe_stddev=sharpe_std,
                    num_trials=len(trial_sharpes),
                )

        elapsed = time.monotonic() - start_time
        return OptimizationResult(
            strategy_name=self._strategy_cls.__name__,
            symbols=self._symbols,
            timeframe=self._timeframe.value,
            rank_by=self._rank_by,
            total_combinations=len(self._combinations),
            completed_combinations=len(results),
            failed_combinations=failed,
            elapsed_seconds=round(elapsed, 2),
            entries=entries,
            walk_forward=True,
            num_folds=len(folds),
            deflated_sharpe=dsr,
            cost_profile=self._cost_profile,
        )

    # ------------------------------------------------------------------
    # Shared helper
    # ------------------------------------------------------------------

    async def _run_single_backtest(
        self,
        *,
        combo_params: dict[str, Any],
        strategy_id: str,
        bars_by_symbol: dict[str, list[OHLCVBar]],
    ) -> BacktestResult:
        """Instantiate a strategy + runner for one backtest pass.

        WP1.3a (SY-13a-17, fixes A-07): ``bracket_*`` keys must be split out
        of ``combo_params`` and forwarded to ``BacktestRunner`` exactly like
        ``apps.api.routers.runs._extract_bracket_config`` does for a live
        request -- previously only ``trailing_stop_pct`` was forwarded, so
        every momentum_breakout/sl_tp_reversion optimisation ran with NO
        bracket exit at all.  ``allow_pyramiding`` is read the same way, if
        the grid includes it.
        """
        strategy_params = dict(combo_params)
        bracket_config: dict[str, object] = {}
        for key in (
            "bracket_mode",
            "bracket_stop_loss_pct",
            "bracket_take_profit_pct",
            "bracket_atr_sl_multiplier",
            "bracket_atr_tp_multiplier",
            "bracket_atr_period",
        ):
            if key in strategy_params:
                bracket_config[key] = strategy_params.pop(key)
        trailing_stop_pct: float | None = strategy_params.get("trailing_stop_pct")
        raw_allow_pyramiding = strategy_params.pop("allow_pyramiding", None)
        allow_pyramiding = (
            raw_allow_pyramiding if isinstance(raw_allow_pyramiding, bool) else None
        )

        strategy = self._strategy_cls(
            strategy_id=strategy_id,
            params=strategy_params,
        )
        runner = BacktestRunner(
            strategies=[strategy],
            symbols=self._symbols,
            timeframe=self._timeframe,
            initial_capital=self._initial_capital,
            cost_profile=self._cost_profile,
            trailing_stop_pct=trailing_stop_pct,
            bracket_config=bracket_config,
            allow_pyramiding=allow_pyramiding,
            enable_circuit_breaker=self._enable_circuit_breaker,
            seed=42,
            mtf_signals=self._mtf_selected,
        )
        # WP2.3 (SY-23-18): the optimizer aligned and checked once; inner runners
        # trim and build the timeline but record nothing and skip the check.
        # WP2.4 (T-24): likewise the source was selected once; inner runners skip coverage.
        return await runner.run(
            bars_by_symbol, record_alignment=False, select_mtf_context=False
        )

    def _extract_metrics(self, result: BacktestResult) -> dict[str, float | None]:
        """Extract the standard metric dict from a BacktestResult.

        Rankable metrics (present in SUPPORTED_METRICS): sharpe_ratio, sortino_ratio,
        calmar_ratio, total_return_pct, cagr, profit_factor, win_rate, max_drawdown_pct.
        Informational-only (not rankable): total_trades, final_equity,
        total_fees_paid, exposure_pct.
        """
        return {
            "sharpe_ratio": result.sharpe_ratio,
            "sortino_ratio": result.sortino_ratio,
            "calmar_ratio": result.calmar_ratio,
            "total_return_pct": result.total_return_pct,
            "cagr": result.cagr,
            "profit_factor": result.profit_factor,
            "win_rate": result.win_rate,
            "max_drawdown_pct": result.max_drawdown_pct,
            "total_trades": float(result.total_trades),
            "final_equity": float(result.final_equity),
            "total_fees_paid": float(result.total_fees_paid),
            "exposure_pct": result.exposure_pct,
        }
