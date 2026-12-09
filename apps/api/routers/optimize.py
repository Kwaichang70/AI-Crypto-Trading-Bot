"""
apps/api/routers/optimize.py
------------------------------
Parameter optimization endpoints.

POST /api/v1/optimize       — Run a grid search over strategy parameters,
                              execute sequential backtests, return ranked results,
                              and persist the run + entries to the database.
GET  /api/v1/optimize       — List all past optimization runs (summary, no entries).
GET  /api/v1/optimize/{id}  — Retrieve one optimization run with its full entry list.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pydantic.alias_generators import to_camel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from api.db import get_db
from api.db.models import OptimizationEntryORM, OptimizationRunORM
from api.db.research_tx import apply_timeouts, classify_timeout
from api.schemas import CostProfileSummary
from api.services import admission, kill_switch, live_presence
from api.services.cost_profiles import (
    bar_alignment_http_error,
    check_backtest_request_bounds,
    cost_response_fields,
    metrics_response_fields,
    mtf_context_response_fields,
    new_run_cost_profile_or_422,
    requested_bar_window,
    stamp_cost_config,
)
from api.services.research_size import check_job_size
from common.types import TimeFrame
from data.bar_alignment import BarAlignmentError
from api.routers import runs as _runs_router  # module import: tests patch ``runs._window_now``
# TODO(sprint-30): extract to api.services.market_data / api.services.strategy_registry
from api.routers.runs import (
    _fetch_bars_for_backtest,
    _get_strategy_registry,
)
from trading.exit_config import (
    ExitConfigError,
    policy_cost_model,
    validate_param_grid_exit_config,
)
from trading.optimizer import SUPPORTED_METRICS, OptimizationAborted, ParameterOptimizer
from trading.safety import BACKTEST_CIRCUIT_BREAKER_DEFAULT

__all__ = ["router"]


def _optimize_exit_config_error_detail(exc: ExitConfigError) -> dict[str, Any]:
    """WP13a-C-01 (security/critic round 2): the optimizer's 422 envelope is
    COMBINATION-scoped, not field-scoped -- a sibling of
    ``api.routers.runs._exit_config_error_detail`` rather than a reuse of
    it, matching ``apps/ui/src/lib/types.ts::OptimizeExitConfigIssue``
    exactly: every ``errors[]`` item carries ``combo_index`` (which grid
    combination failed) and ``params`` (its full parameter dict), with
    ``field`` always the PLAIN field name (never a composite
    ``combo[i].field`` string). ``total_invalid`` is the real count across
    every combination, independent of the 20-item cap on ``errors[]``.
    """
    combo_issues = getattr(exc, "combo_issues", ())
    detail: dict[str, Any] = {
        "code": exc.code,
        "errors": [
            {
                "combo_index": issue.combo_index,
                "params": issue.params,
                "field": issue.field,
                "reason": issue.reason,
                "value": issue.value,
                "min": issue.min,
                "max": issue.max,
                "message": issue.message,
            }
            for issue in combo_issues
        ],
        "total_invalid": getattr(exc, "total_invalid", len(combo_issues)),
    }
    if exc.warnings:
        detail["warnings"] = [
            {"code": w.code, "field": w.field, "message": w.message} for w in exc.warnings
        ]
    return detail

router = APIRouter(prefix="/optimize", tags=["optimize"])
logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------


class OptimizeRequest(BaseModel):
    """Request body for POST /api/v1/optimize."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
    )

    strategy_name: str = Field(
        description="Strategy identifier: ma_crossover | rsi_mean_reversion | breakout"
    )
    param_grid: dict[str, list[Any]] = Field(
        description=(
            "Parameter name -> list of values to search. "
            'Example: {"fast_period": [5, 10, 20], "slow_period": [30, 50, 100]}'
        )
    )
    symbols: list[str] = Field(
        min_length=1,
        description="CCXT-format trading pairs, e.g. ['BTC/USD']",
    )
    timeframe: str = Field(
        default="1h",
        description="OHLCV candle timeframe",
    )
    backtest_start: datetime = Field(
        description="Backtest start datetime (ISO-8601, UTC)",
    )
    backtest_end: datetime = Field(
        description="Backtest end datetime (ISO-8601, UTC)",
    )
    initial_capital: str = Field(
        default="10000",
        description="Starting capital in quote currency",
    )
    rank_by: str = Field(
        default="sharpe_ratio",
        description="Metric to rank results by",
    )
    top_n: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of top results to return",
    )
    max_combinations: int = Field(
        default=500,
        ge=1,
        le=1000,
        description="Hard cap on total parameter combinations",
    )
    cost_profile: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "WP2.1: cost-profile registry id applied to EVERY combination "
            "(any registry id, legacy / stress / diagnostic included).  None -> "
            "the platform default profile.  Unknown ids give 422 'unknown_cost_profile'."
        ),
    )

    @field_validator("symbols")
    @classmethod
    def _symbols_are_unique(cls, v: list[str]) -> list[str]:
        """WP2.3 (CF-23-20): order-preserving uniqueness; a duplicate is a 422.

        The engine rejects a duplicate symbol (it double-counts exposure); fail at the
        API edge instead of as a 500.  Nothing is deduped and no value is echoed.
        """
        if len(set(v)) != len(v):
            raise ValueError("symbols must be unique")
        return v


class OptimizeEntryResponse(BaseModel):
    """One optimization result entry."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
    )

    rank: int
    params: dict[str, Any]
    metrics: dict[str, float | None]


class OptimizationRunSummary(BaseModel):
    """Summary of one past optimization run (no entries). Used by GET /api/v1/optimize."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
    )

    optimization_run_id: uuid.UUID
    strategy_name: str
    symbols: list[str]
    timeframe: str
    rank_by: str
    total_combinations: int
    completed_combinations: int
    failed_combinations: int
    elapsed_seconds: float
    created_at: datetime
    # WP2.1b (SY-21-08 / SY-21-10): cost-model transparency, server-computed from
    # ``optimization_runs.run_metadata`` by the SAME helper the run endpoints use
    # (``cost_response_fields``) -- identical field names and legacy semantics.
    cost_profile: CostProfileSummary | None = Field(
        default=None,
        description=(
            "Cost profile every combination was simulated with.  For a legacy run "
            "(run_metadata NULL / no cost_profile key / malformed) this is the inferred "
            "legacy profile (id 'legacy_backtest_v0', source 'legacy_inferred')."
        ),
    )
    legacy_costs: bool = Field(
        default=False,
        description=(
            "True iff run_metadata has no persisted cost profile, or its profile is a "
            "legacy_* id, or the persisted value is invalid."
        ),
    )
    cost_profile_invalid: bool = Field(
        default=False,
        description="True iff a cost profile was persisted but is malformed (treated as legacy).",
    )
    legacy_exit_semantics: bool = Field(
        default=False,
        description="True iff run_metadata carries no engine_semantics block.",
    )
    live_equivalent_costs: bool = Field(
        default=False,
        description=(
            "True iff run_metadata holds a valid persisted live-equivalent REGISTRY cost "
            "profile that is not legacy (same rule as RunResponse.live_equivalent_costs)."
        ),
    )
    legacy_metrics: bool = Field(
        default=False,
        description=(
            "WP2.5 (SY-25-13): True iff run_metadata has no known engine_semantics.metrics "
            "marker, so the ranking metrics (Sharpe, Sortino, ...) were computed before the "
            "per-bar sampling and are not comparable with current runs.  Server-computed."
        ),
    )
    legacy_mtf_context: bool = Field(
        default=False,
        description=(
            "WP2.4 (SY-24-08): True iff the strategy consumed the multi-timeframe signals "
            "(dca_rsi_hybrid, rsi_mean_reversion, model_strategy, ensemble) and run_metadata "
            "has no known engine_semantics.mtf_context marker, so the ranking was computed "
            "on boot-frozen provider values.  Server-computed."
        ),
    )
    mtf_context_status: str | None = Field(
        default=None,
        description=(
            "WP2.4 (SY-24-07): run_metadata['mtf_context']['status'] (not_used, unavailable, "
            "partial or pit) or None.  An optimize run's status can differ from a single "
            "re-backtest of its best combination (CF-P2-05).  Server-computed."
        ),
    )


class OptimizeResponse(BaseModel):
    """Response for POST /api/v1/optimize and GET /api/v1/optimize/{id}."""

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,
    )

    optimization_run_id: uuid.UUID
    strategy_name: str
    symbols: list[str]
    timeframe: str
    rank_by: str
    total_combinations: int
    completed_combinations: int
    failed_combinations: int
    elapsed_seconds: float
    entries: list[OptimizeEntryResponse]
    cost_profile: CostProfileSummary | None = Field(
        default=None,
        description=(
            "WP2.1 / WP2.1b: the cost profile every combination was simulated with.  "
            "POST returns the profile just persisted in run_metadata; GET returns the "
            "persisted one.  For a legacy run (run_metadata NULL / no cost_profile key / "
            "malformed) it is the inferred legacy profile (id 'legacy_backtest_v0', "
            "source 'legacy_inferred') and legacy_costs is true."
        ),
    )
    legacy_costs: bool = Field(
        default=False,
        description=(
            "True iff run_metadata has no persisted cost profile, or its profile is a "
            "legacy_* id, or the persisted value is invalid."
        ),
    )
    cost_profile_invalid: bool = Field(
        default=False,
        description="True iff a cost profile was persisted but is malformed (treated as legacy).",
    )
    legacy_exit_semantics: bool = Field(
        default=False,
        description="True iff run_metadata carries no engine_semantics block.",
    )
    live_equivalent_costs: bool = Field(
        default=False,
        description=(
            "True iff run_metadata holds a valid persisted live-equivalent REGISTRY cost "
            "profile that is not legacy (same rule as RunResponse.live_equivalent_costs)."
        ),
    )
    legacy_metrics: bool = Field(
        default=False,
        description=(
            "WP2.5 (SY-25-13): True iff run_metadata has no known engine_semantics.metrics "
            "marker, so the ranking metrics (Sharpe, Sortino, ...) were computed before the "
            "per-bar sampling and are not comparable with current runs.  Server-computed."
        ),
    )
    legacy_mtf_context: bool = Field(
        default=False,
        description=(
            "WP2.4 (SY-24-08): True iff the strategy consumed the multi-timeframe signals "
            "(dca_rsi_hybrid, rsi_mean_reversion, model_strategy, ensemble) and run_metadata "
            "has no known engine_semantics.mtf_context marker, so the ranking was computed "
            "on boot-frozen provider values.  Server-computed."
        ),
    )
    mtf_context_status: str | None = Field(
        default=None,
        description=(
            "WP2.4 (SY-24-07): run_metadata['mtf_context']['status'] (not_used, unavailable, "
            "partial or pit) or None.  An optimize run's status can differ from a single "
            "re-backtest of its best combination (CF-P2-05).  Server-computed."
        ),
    )


def _scrub_non_finite(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Entry metrics with every non-finite float replaced by ``None`` (SY-25-22).

    Applied at the persistence and response edge only: PostgreSQL JSONB and the JSON
    response encoder reject ``inf`` / ``nan``, and WP2.5 can now yield ``+inf`` CAGR /
    Calmar (a short span, where HEAD raised) next to Sortino's existing ``+inf``.  The
    optimizer's in-memory entries and ranking are untouched; finite values and ``None``
    pass through unchanged (byte-identical).  Never logs.
    """
    return {
        k: (None if isinstance(v, float) and not math.isfinite(v) else v)
        for k, v in metrics.items()
    }


# ---------------------------------------------------------------------------
# POST /api/v1/optimize — run grid search + persist
# ---------------------------------------------------------------------------


@router.post(
    "",
    response_model=OptimizeResponse,
    status_code=status.HTTP_200_OK,
    summary="Run parameter grid search optimization",
    responses={
        400: {"description": "Invalid strategy, params, or date range"},
        502: {"description": "Exchange unreachable"},
    },
)
async def run_optimization(
    body: OptimizeRequest,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> OptimizeResponse:
    """
    Execute a grid search over the strategy parameter space.

    Fetches OHLCV data once, then runs a backtest for each parameter
    combination. Returns ranked results by the chosen metric and persists
    the run + entries to the database for later retrieval.
    """
    log = logger.bind(
        endpoint="optimize",
        strategy_name=body.strategy_name,
        symbols=body.symbols,
    )
    log.info("optimize.requested")

    # Validate strategy name
    registry = _get_strategy_registry()
    strategy_name = body.strategy_name.lower().replace("-", "_")
    if strategy_name not in registry:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown strategy: {body.strategy_name!r}. "
            f"Available: {sorted(registry.keys())}",
        )

    strategy_cls = registry[strategy_name]

    # WP2.1 (U-2, SY-21-03): optimize accepts ANY registry id (the same rule
    # as backtest).  Resolved first: it is the exit-validation basis below.
    cost_profile = new_run_cost_profile_or_422(body.cost_profile, mode="optimize")

    # Validate rank_by metric
    if body.rank_by not in SUPPORTED_METRICS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported rank_by: {body.rank_by!r}. "
            f"Supported: {sorted(SUPPORTED_METRICS)}",
        )

    # Validate date range
    if body.backtest_start >= body.backtest_end:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="backtest_start must be before backtest_end",
        )

    # WP13a-S-R3-03 (security round 3, Info): an empty value list on ANY
    # paramGrid key makes the full cross-product 0 (``math.prod`` of a list
    # containing a 0-length factor is 0), which is <= max_combinations and
    # so would otherwise sail straight through the cap check below into a
    # vacuous 200 with zero combinations run -- reject it explicitly, with
    # a clear message, before that cap check.
    _empty_grid_keys = sorted(k for k, v in body.param_grid.items() if len(v) == 0)
    if _empty_grid_keys:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"paramGrid values must be non-empty lists; empty for: "
                f"{_empty_grid_keys}."
            ),
        )

    # WP13a-S-R2-01 (security round 2): enforce the SAME max_combinations
    # cap ``ParameterOptimizer.__init__`` applies today (identical status
    # code and message), but BEFORE the exit-config pre-validation below --
    # otherwise an oversized grid would pay the full, unbounded per-
    # combination validation cost on the event loop before ever reaching
    # the cap. This restores the baseline ordering (cheap size check first).
    total_grid_combinations = math.prod(len(v) for v in body.param_grid.values())
    if total_grid_combinations > body.max_combinations:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Parameter grid produces {total_grid_combinations} combinations, "
                f"exceeding max_combinations={body.max_combinations}. "
                f"Reduce the grid or increase max_combinations."
            ),
        )

    # WP1.3a (SY-13a-17): pre-validate EVERY grid combination's exit config
    # before any bar fetch (a 422 here costs nothing; a bar fetch is a real
    # exchange round trip). ``ExitConfigError`` is a ``ValueError``
    # subclass, so it MUST be caught before the generic ``except
    # ValueError`` below (G-3) or it would silently map to 400.
    try:
        # WP2.1 (SY-21-06): the stricter of the default and the run's profile.
        validate_param_grid_exit_config(
            strategy_cls, body.param_grid, cost=policy_cost_model(cost_profile)
        )
    except ExitConfigError as exc:
        log.warning(
            "optimize.exit_config_invalid",
            code=exc.code,
            total_invalid=getattr(exc, "total_invalid", None),
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=_optimize_exit_config_error_detail(exc),
        ) from exc

    timeframe = TimeFrame(body.timeframe)

    # WP2.3 P0 SEC-02: fixed 422 codes for an oversized / pre-genesis / too-wide history
    # request, before the (real) exchange round trips of the fetch below.
    check_backtest_request_bounds(
        start=body.backtest_start,
        end=body.backtest_end,
        timeframe=timeframe,
        n_symbols=len(body.symbols),
    )
    _job_size = await check_job_size(  # CF-97-32 (UQ-97-7): the per-server cap, same place
        kind="optimize",
        start=body.backtest_start,
        end=body.backtest_end,
        timeframe=timeframe,
        n_symbols=len(body.symbols),
    )

    # CF-97-03 (P7a): one research slot per process (refuse-only); no claim exists here.
    lease = admission.try_acquire("optimize", size=_job_size)
    try:
        # WP2.3 (SY-23-14, SEC-01): read ``now`` ONCE, BEFORE the fetch (see create_run).
        bar_window_now = _runs_router._window_now()

        # Step 1: Fetch OHLCV data ONCE
        bars_by_symbol = await _fetch_bars_for_backtest(
            symbols=body.symbols,
            timeframe=timeframe,
            start=body.backtest_start,
            end=body.backtest_end,
            log=log,
            now=bar_window_now,
        )

        # Step 2: Build and run optimizer
        try:
            optimizer = ParameterOptimizer(
                strategy_cls=strategy_cls,
                symbols=body.symbols,
                timeframe=timeframe,
                param_grid=body.param_grid,
                initial_capital=Decimal(body.initial_capital),
                rank_by=body.rank_by,
                top_n=body.top_n,
                max_combinations=body.max_combinations,
                cost_profile=cost_profile,
                # WP2.1c (SY-21-13, GAP-05): every combination runs with the breaker;
                # persisted below as ``run_metadata.engine_semantics``.  No API toggle.
                enable_circuit_breaker=BACKTEST_CIRCUIT_BREAKER_DEFAULT,
                # CF-97-76: stop between combinations once the kill switch is latched; the
                # check is fail-closed (an unloaded latch state also stops the run).
                # CF-97-101: a large job also yields at its next combination to a live run.
                stop_when=lambda: kill_switch.is_active()
                or (_job_size > live_presence.LIVE_FLOOR and live_presence.blocks_large_research()),
            )
        except ExitConfigError as exc:
            # Defence in depth: ParameterOptimizer.__init__ also validates.
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=_optimize_exit_config_error_detail(exc),
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        log.info(
            "optimize.starting",
            total_combinations=optimizer.total_combinations,
            rank_by=body.rank_by,
        )

        # WP2.3 (SY-23-08/14/18): the requested window (``now`` read here, in the router,
        # through the same seam as backtest) and a 422 for a rejected alignment.  The
        # ``BarAlignmentError`` branch is the only one: the optimizer never swallows it into
        # ``failed_combinations``, and no ``str(exc)`` reaches the log or the response.
        try:
            result = await optimizer.run(
                bars_by_symbol,
                requested_window=requested_bar_window(
                    body.backtest_start,
                    body.backtest_end,
                    timeframe,
                    bar_window_now,
                ),
            )
        except BarAlignmentError as exc:
            log.warning(
                "optimize.bar_alignment_rejected",
                code=exc.code,
                error_type="BarAlignmentError",
            )
            raise bar_alignment_http_error(exc) from exc
        except OptimizationAborted as exc:
            # CF-97-76: nothing was added to the session (persistence happens only after a
            # complete run), so no row exists; the lease is released by the ``finally`` below.
            _code = exc.code if kill_switch.is_active() else "aborted_live_run"  # D-115: truthful
            if _code == exc.code:
                log.warning("optimize.aborted_kill_switch", code=_code)
            else:
                log.warning("optimize.aborted_live_run", code=_code)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": _code},
            ) from exc

        # Step 3: Build response entry list
        entries = [
            OptimizeEntryResponse(
                rank=e.rank,
                params=e.params,
                metrics=_scrub_non_finite(e.metrics),
            )
            for e in result.entries
        ]

        # Step 4: Persist optimization run + entries to DB
        # WP2.1b (SY-21-08): freeze the cost model next to the ranking, so an optimizer
        # result stays attributable to the profile that produced it.  Same two keys and
        # the same writer as a backtest run's ``config`` (``stamp_cost_config``).
        effective_profile = result.cost_profile if result.cost_profile is not None else cost_profile
        run_metadata: dict[str, Any] = {}
        stamp_cost_config(
            run_metadata,
            effective_profile,
            mode="optimize",
            backtest_circuit_breaker=optimizer.circuit_breaker_enabled,
        )
        # WP2.3 (SY-23-16): the alignment report of the whole run (aligned once, SY-23-18).
        # Compare runs by ``presence_digest``, not ``fingerprint`` (warm-up 0 in the optimizer).
        if optimizer.last_alignment is not None:
            run_metadata["bar_alignment"] = optimizer.last_alignment.to_metadata()
        # WP2.4 (SY-24-07): the run-level MTF-context report (one selection per run, not per
        # combination).  Built from the run's bars and the source it was given -- none in Phase A,
        # so ``source == "unavailable"`` -- never from the request.
        if optimizer.last_mtf_context is not None:
            run_metadata["mtf_context"] = optimizer.last_mtf_context.to_metadata()
        # WP2.6 (SY-26-10/16): the data block of the cache path (see create_run); never a
        # request field.
        if isinstance(ohlcv_block := getattr(bars_by_symbol, "ohlcv_data", None), dict):
            run_metadata["ohlcv_data"] = ohlcv_block

        orm_run = OptimizationRunORM(
            id=uuid.uuid4(),
            strategy_name=result.strategy_name,
            symbols=result.symbols,
            timeframe=result.timeframe,
            rank_by=result.rank_by,
            total_combinations=result.total_combinations,
            completed_combinations=result.completed_combinations,
            failed_combinations=result.failed_combinations,
            elapsed_seconds=float(result.elapsed_seconds),
            run_metadata=run_metadata,
        )
        await apply_timeouts(db)
        db.add(orm_run)
        await db.flush()  # Assign PK before inserting child rows

        for e in result.entries:
            db.add(
                OptimizationEntryORM(
                    id=uuid.uuid4(),
                    optimization_run_id=orm_run.id,
                    rank=e.rank,
                    params=e.params,
                    metrics=_scrub_non_finite(e.metrics),
                )
            )

        await db.commit()

        log.info(
            "optimize.persisted",
            optimization_run_id=str(orm_run.id),
            entries=len(result.entries),
        )

        return OptimizeResponse(
            optimization_run_id=orm_run.id,
            strategy_name=result.strategy_name,
            symbols=result.symbols,
            timeframe=result.timeframe,
            rank_by=result.rank_by,
            total_combinations=result.total_combinations,
            completed_combinations=result.completed_combinations,
            failed_combinations=result.failed_combinations,
            elapsed_seconds=result.elapsed_seconds,
            entries=entries,
            # POST and GET share one code path: what is returned here is exactly what a
            # later GET /optimize/{id} derives from the persisted ``run_metadata``.
            **cost_response_fields(run_metadata, "optimize"),
            **metrics_response_fields(run_metadata, "optimize"),
            **mtf_context_response_fields(run_metadata, "optimize", orm_run.strategy_name),
        )

    except Exception as exc:
        if (http := classify_timeout(exc, "optimize")) is not None:
            raise http from exc
        raise
    finally:
        lease.release()

# ---------------------------------------------------------------------------
# GET /api/v1/optimize — list all past optimization runs
# ---------------------------------------------------------------------------


@router.get(
    "",
    response_model=list[OptimizationRunSummary],
    status_code=status.HTTP_200_OK,
    summary="List all past optimization runs",
    description=(
        "Returns a list of all persisted optimization runs ordered by creation "
        "time descending. Entry details are not included; use GET /{id} for those."
    ),
)
async def list_optimization_runs(
    db: Annotated[AsyncSession, Depends(get_db)],
) -> list[OptimizationRunSummary]:
    """
    List all persisted optimization runs, newest first.

    Parameters
    ----------
    db:
        Injected async database session.

    Returns
    -------
    list[OptimizationRunSummary]
        Summary records for all optimization runs. Empty list when none exist.
    """
    log = logger.bind(endpoint="list_optimization_runs")
    log.info("optimize.list_requested")

    stmt = select(OptimizationRunORM).order_by(OptimizationRunORM.created_at.desc())
    rows = (await db.execute(stmt)).scalars().all()

    log.info("optimize.listed", count=len(rows))

    return [
        OptimizationRunSummary(
            optimization_run_id=row.id,
            strategy_name=row.strategy_name,
            symbols=list(row.symbols),
            timeframe=row.timeframe,
            rank_by=row.rank_by,
            total_combinations=row.total_combinations,
            completed_combinations=row.completed_combinations,
            failed_combinations=row.failed_combinations,
            elapsed_seconds=float(row.elapsed_seconds),
            created_at=row.created_at,
            # WP2.1b: NULL / missing / malformed run_metadata is legacy, never a 500.
            **cost_response_fields(row.run_metadata, "optimize"),
            **metrics_response_fields(row.run_metadata, "optimize"),
            **mtf_context_response_fields(row.run_metadata, "optimize", row.strategy_name),
        )
        for row in rows
    ]


# ---------------------------------------------------------------------------
# GET /api/v1/optimize/{optimization_run_id} — get one run with entries
# ---------------------------------------------------------------------------


@router.get(
    "/{optimization_run_id}",
    response_model=OptimizeResponse,
    status_code=status.HTTP_200_OK,
    summary="Get a single optimization run with its ranked entries",
    responses={
        404: {"description": "Optimization run not found"},
    },
)
async def get_optimization_run(
    optimization_run_id: uuid.UUID,
    db: Annotated[AsyncSession, Depends(get_db)],
) -> OptimizeResponse:
    """
    Retrieve a persisted optimization run with its full ranked entry list.

    Parameters
    ----------
    optimization_run_id:
        UUID of the optimization run to retrieve.
    db:
        Injected async database session.

    Returns
    -------
    OptimizeResponse
        The run record with all ranked parameter entries.

    Raises
    ------
    HTTPException 404:
        When no run with the given ID exists.
    """
    log = logger.bind(
        endpoint="get_optimization_run",
        optimization_run_id=str(optimization_run_id),
    )
    log.info("optimize.get_requested")

    stmt = (
        select(OptimizationRunORM)
        .where(OptimizationRunORM.id == optimization_run_id)
        .options(selectinload(OptimizationRunORM.entries))
    )
    row = (await db.execute(stmt)).scalar_one_or_none()

    if row is None:
        log.warning("optimize.not_found")
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Optimization run {optimization_run_id} not found",
        )

    log.info("optimize.found", entries=len(row.entries))

    entries = [
        OptimizeEntryResponse(
            rank=e.rank,
            params=e.params,
            metrics=_scrub_non_finite(
                {k: (float(v) if v is not None else None) for k, v in e.metrics.items()}
            ),
        )
        for e in row.entries
    ]

    return OptimizeResponse(
        optimization_run_id=row.id,
        strategy_name=row.strategy_name,
        symbols=list(row.symbols),
        timeframe=row.timeframe,
        rank_by=row.rank_by,
        total_combinations=row.total_combinations,
        completed_combinations=row.completed_combinations,
        failed_combinations=row.failed_combinations,
        elapsed_seconds=float(row.elapsed_seconds),
        entries=entries,
        # WP2.1b: NULL / missing / malformed run_metadata is legacy, never a 500.
        **cost_response_fields(row.run_metadata, "optimize"),
        **metrics_response_fields(row.run_metadata, "optimize"),
        **mtf_context_response_fields(row.run_metadata, "optimize", row.strategy_name),
    )
