"""
apps/api/config.py
------------------
Application configuration loaded from environment variables and .env file.
Uses Pydantic Settings v2 for strict validation and type safety.
Environment variables always take priority over .env file values.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Mapping
from functools import lru_cache
from typing import Any, Literal
from urllib.parse import quote

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "Settings",
    "get_settings",
    "iter_settings_secrets",
    "register_settings_secrets",
    "warn_ignored_cost_profile_env",
]

# CF-97-37: SHA-256 digests of well-known placeholder keys.  A hash cannot be
# entropy-tested, so a denylist is the honest scope of production rule 3.
_WEAK_API_KEY_HASHES: frozenset[str] = frozenset(
    hashlib.sha256(k.encode()).hexdigest()
    for k in (
        "", "changeme", "password", "secret", "test", "dev",
        "my-secret-api-key", "my-secret-key", "test-integration-api-key-2026",
    )
)


class Settings(BaseSettings):
    """
    Central application settings.

    All values are read from environment variables first, then from the
    .env file at project root. SecretStr fields are never serialised to
    logs or JSON by default.
    """

    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        # CF36-SEC-08: a ValidationError would echo ``input_value`` (DB password,
        # admin key).  ``get_settings()`` runs at import (``app = create_app()``)
        # before any logging exists, so this is the only possible control.
        hide_input_in_errors=True,
    )

    # ------------------------------------------------------------------
    # Application
    # ------------------------------------------------------------------
    app_name: str = Field(default="AI Crypto Trading Bot", description="Human-readable app name")
    app_version: str = Field(default="0.1.0", description="Semantic version string")
    debug: bool = Field(default=False, description="Enable debug mode — never True in production")
    environment: Literal["development", "test", "production"] = Field(
        default="development",
        description=(
            "Deployment environment (env ENVIRONMENT). 'production' enforces the "
            "posture checks in _validate_production_posture and switches off "
            "?api_key= and the docs URLs. Compose feeds it from TRADING_ENVIRONMENT."
        ),
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Structured log level"
    )

    # ------------------------------------------------------------------
    # API server
    # ------------------------------------------------------------------
    host: str = Field(default="0.0.0.0", description="Uvicorn bind host")  # noqa: S104
    port: int = Field(default=8000, ge=1024, le=65535, description="Uvicorn bind port")
    allowed_origins: list[str] = Field(
        default=["http://localhost:3000"],
        description="CORS allowed origins for the Next.js frontend",
    )

    # ------------------------------------------------------------------
    # API authentication
    # ------------------------------------------------------------------
    api_key_hash: str = Field(
        default="",
        description=(
            "SHA-256 hex digest of the valid (primary) API key. "
            "Generate with: echo -n 'my-secret-key' | sha256sum | awk '{print $1}'. "
            "When empty and require_api_auth=False, auth is disabled (dev mode). "
            "NEVER store the raw API key here — only the hash."
        ),
    )
    # SEC-003 (Sprint 45): zero-downtime API key rotation.
    #
    # Setting api_key_hash_secondary to the SHA-256 of a SECOND valid key
    # lets that key authenticate alongside the primary during a rotation
    # window.  Typical workflow:
    #   1. Generate new key.  Move CURRENT hash to api_key_hash_secondary.
    #      Put NEW hash in api_key_hash.  Reload settings (or restart).
    #   2. Roll out the new raw key to all clients.
    #   3. Once every client is migrated, clear api_key_hash_secondary.
    #
    # Both fields are compared via hmac.compare_digest so timing attacks
    # cannot distinguish primary-match from secondary-match from invalid.
    api_key_hash_secondary: str = Field(
        default="",
        description=(
            "SHA-256 hex digest of a secondary (grace-period) API key.  "
            "SEC-003 rotation aid: leave the previous hash here while "
            "clients migrate to a new key, then clear after rollout."
        ),
    )
    require_api_auth: bool = Field(
        default=False,
        description=(
            "Master switch for API key authentication. "
            "False = all endpoints open (local dev). "
            "True = all non-public endpoints require a valid API key."
        ),
    )

    # ------------------------------------------------------------------
    # Rate limiting (SEC-S2-001)
    # ------------------------------------------------------------------
    rate_limit_enabled: bool = Field(
        default=True,
        description=(
            "Master switch for API rate limiting. "
            "True = enforce per-IP rate limits on all non-exempt endpoints. "
            "False = disable rate limiting (only for local dev/testing). "
            "MUST be True in production."
        ),
    )
    rate_limit_auth_failures: str = Field(
        default="5/minute",
        description=(
            "Rate limit for authentication failures per IP. "
            "Uses limits library syntax: '5/minute', '10/hour', etc. "
            "Tight limit to prevent brute-force API key guessing."
        ),
    )
    rate_limit_write: str = Field(
        default="30/minute",
        description=(
            "Rate limit for write endpoints (POST, PUT, PATCH, DELETE) per IP. "
            "Uses limits library syntax: '30/minute', '60/hour', etc."
        ),
    )
    rate_limit_read: str = Field(
        default="120/minute",
        description=(
            "Rate limit for read endpoints (GET) per IP. "
            "Uses limits library syntax: '120/minute', '300/hour', etc."
        ),
    )
    trusted_proxy_count: int = Field(
        default=0,
        ge=0,
        le=10,
        description=(
            "Number of trusted reverse proxy hops between the internet and this service. "
            "0 (default) = direct connection mode — X-Forwarded-For is ignored entirely. "
            "This is the safe default and prevents IP spoofing via forged XFF headers. "
            "Set to 1 if behind a single nginx/ALB/Cloudflare proxy. "
            "SECURITY: Never set higher than the actual number of controlled proxy hops. "
            "Clients can inject arbitrary entries at the left of XFF; only the "
            "proxy-appended rightmost entries are trustworthy. (CR-RL-002)"
        ),
    )
    max_request_body_bytes: int = Field(
        default=1_048_576,  # 1 MiB
        ge=1024,
        description=(
            "WP1.3a round 6 (user decision): hard cap on every request body "
            "size, in bytes, enforced by BodySizeLimitMiddleware BEFORE "
            "routing, rate-limiting or any request-body parsing. Applies to "
            "every method that can carry a body (POST/PUT/PATCH/DELETE); "
            "GET/HEAD/OPTIONS and health/metrics endpoints are unaffected. "
            "Enforced both via Content-Length (fast-path, before any body "
            "is read) and while streaming (for chunked requests or requests "
            "with no Content-Length), without buffering the whole body. "
            "There are no upload endpoints in apps/api, so 1 MiB comfortably "
            "covers every legitimate request (create/optimize/promote/"
            "resume bodies) while bounding the amplification class closed "
            "by WP1.3a's exit-config fixes at the transport layer too."
        ),
    )

    # ------------------------------------------------------------------
    # Observability — Prometheus
    # ------------------------------------------------------------------
    prometheus_enabled: bool = Field(
        default=True,
        description=(
            "Master switch for the Prometheus /metrics scrape endpoint. "
            "True = register GET /metrics with Prometheus text exposition format. "
            "False = endpoint is not mounted (useful for minimal deployments). "
            "Controlled by PROMETHEUS_ENABLED environment variable."
        ),
    )

    # ------------------------------------------------------------------
    # Database (PostgreSQL via asyncpg)
    # ------------------------------------------------------------------
    database_url: SecretStr = Field(
        default=SecretStr(""),
        description=(
            "Async PostgreSQL DSN. "
            "Format: postgresql+asyncpg://user:pass@host:5432/dbname. "
            "If empty, assembled from POSTGRES_* environment variables."
        ),
    )
    postgres_host: str = Field(default="localhost", description="PostgreSQL host")
    postgres_port: int = Field(default=5432, description="PostgreSQL port")
    postgres_db: str = Field(default="trading_bot", description="PostgreSQL database name")
    postgres_user: str = Field(default="trading", description="PostgreSQL user")
    postgres_password: SecretStr = Field(
        default=SecretStr(""), description="PostgreSQL password -- never logged"
    )

    @model_validator(mode="before")
    @classmethod
    def assemble_database_url(cls, values: dict[str, Any]) -> dict[str, Any]:
        """Build database_url from POSTGRES_* vars if not provided directly."""
        db_url = values.get("database_url", "")
        if not db_url:
            host = values.get("postgres_host", "localhost")
            port = values.get("postgres_port", 5432)
            db = values.get("postgres_db", "trading_bot")
            user = values.get("postgres_user", "trading")
            pw_raw = values.get("postgres_password", "")
            # SecretStr arrives as-is in mode="before"; extract the plain value
            pw = pw_raw.get_secret_value() if isinstance(pw_raw, SecretStr) else pw_raw
            # CF-36 SEC-07: percent-encode the password.  A raw ``/ # ? @ : %`` in it
            # either breaks the DSN (asyncpg then raised a ValueError that echoed the
            # password) or defeats URL-userinfo redaction.  SQLAlchemy's ``make_url``
            # decodes it again, so the connection uses the original password.
            pw_q = quote(str(pw), safe="")
            values["database_url"] = (
                f"postgresql+asyncpg://{user}:{pw_q}@{host}:{port}/{db}"
            )
        return values

    @model_validator(mode="after")
    def _validate_cors_when_auth_enabled(self) -> "Settings":
        """SEC-007 (Sprint 43): refuse wildcard origins under production
        auth posture.

        ``allow_credentials=True`` is incompatible with ``allow_origins=["*"]``
        per the CORS spec — browsers will refuse the response — but a
        wildcard prefix/suffix or a literal ``"*"`` is a classic operator
        footgun that bypasses every layer of auth in dev mode reflections.
        When ``require_api_auth`` is on, reject the misconfiguration at
        startup so the API never boots into a vulnerable state.
        """
        if not self.require_api_auth:
            return self
        for origin in self.allowed_origins:
            stripped = origin.strip()
            if stripped == "*" or stripped.startswith("*") or stripped.endswith("*"):
                raise ValueError(
                    f"allowed_origins contains wildcard {origin!r} but "
                    f"require_api_auth=True — wildcards are forbidden under "
                    f"production auth posture (SEC-007)."
                )
        return self
    db_pool_size: int = Field(default=10, ge=1, le=50, description="SQLAlchemy connection pool size")
    db_max_overflow: int = Field(
        default=20, ge=0, le=100, description="SQLAlchemy max overflow connections"
    )
    db_pool_timeout: float = Field(
        default=30.0, gt=0, description="Seconds to wait for a pool connection"
    )
    db_research_statement_timeout_s: int = Field(default=15, ge=5, le=600)  # CF-97-24(4)(b)
    db_research_lock_timeout_s: int = Field(default=5, ge=1, le=60)
    db_application_name: str = Field(default="ai-crypto-bot-api", pattern=r"^[A-Za-z0-9_.-]{1,48}$")

    @model_validator(mode="after")
    def _lock_below_statement(self) -> Settings:
        if self.db_research_lock_timeout_s >= self.db_research_statement_timeout_s:
            raise ValueError("db_research_lock_timeout_s must be below the statement timeout")
        return self

    # ------------------------------------------------------------------
    # Redis (optional caching / job queue)
    # ------------------------------------------------------------------
    redis_url: SecretStr | None = Field(
        default=None,
        description="Redis DSN (may embed a password). Omit to disable Redis integration.",
    )

    # ------------------------------------------------------------------
    # Exchange / CCXT
    # ------------------------------------------------------------------
    exchange_id: str = Field(
        default="binance",
        description="CCXT exchange ID (e.g. 'binance', 'kraken')",
    )
    exchange_api_key: SecretStr | None = Field(
        default=None,
        description="Exchange API key — never logged",
    )
    exchange_api_secret: SecretStr | None = Field(
        default=None,
        description="Exchange API secret — never logged",
    )
    exchange_api_passphrase: SecretStr | None = Field(
        default=None,
        description="Exchange API passphrase (e.g. Coinbase legacy keys) — never logged",
    )

    ohlcv_cache_mode: Literal["off", "read_through", "require"] = Field(
        default="off",
        description=(
            "History cache for backtest/optimize bars (WP2.6): off = exchange only; "
            "read_through = cache, falls back to the exchange; require = fail closed (503 "
            "ohlcv_store_unavailable, also for a request far from the cached range: widen it)"
        ),
    )

    # ------------------------------------------------------------------
    # Live trading safety gates (all three must be satisfied)
    # ------------------------------------------------------------------
    enable_live_trading: bool = Field(
        default=False,
        description=(
            "Master switch for live order placement. Must be True to place real orders. "
            "Enforcement happens in ExecutionEngine, not here."
        ),
    )
    live_trading_confirm_token: SecretStr | None = Field(
        default=None,
        description="Extra safety token required alongside enable_live_trading=True",
    )

    # ------------------------------------------------------------------
    # Live intra-bar exit check (WP1.3b-b)
    # ------------------------------------------------------------------
    live_exit_check_interval_s: int = Field(
        default=300,
        description=(
            "Seconds between intra-bar stop-loss / trailing-stop checks of a LIVE run "
            "(bid-based, confirmed by a second reading ~10 s later; take-profit stays "
            "bar-close only). 0 = off (bar-close exits only). Otherwise an integer in "
            "60..3600; the check is effective only when the interval is below the run's "
            "timeframe. Always off for paper, backtest and smoke runs."
        ),
    )

    # ------------------------------------------------------------------
    # Admin operations (Sprint 50 Cycle 3)
    # ------------------------------------------------------------------
    admin_api_key: SecretStr = Field(
        default=SecretStr(""),
        description=(
            "Plaintext admin key for privileged operations (global kill-switch).  "
            "Validated directly via hmac.compare_digest — NOT hashed like api_key_hash.  "
            "Generate with: openssl rand -hex 32.  "
            "When empty, all admin endpoints return 401 (indistinguishable from absent header).  "
            "Rotate independently of X-API-Key — rotation only affects kill-switch."
        ),
    )

    @field_validator("admin_api_key")
    @classmethod
    def _validate_admin_api_key(cls, v: SecretStr) -> SecretStr:
        """Reject placeholder and weak values at settings load time.

        Rules (empty string = "not configured" sentinel, always allowed):
        1. Value starting with 'REPLACE_ME' (any case) → rejected (placeholder)
        2. Non-empty value shorter than 32 characters → rejected (too short)
        3. Non-empty value that is entirely alphabetic → rejected (no entropy)
        4. Non-empty value that is entirely numeric → rejected (no entropy)

        Pattern mirrors `validate_api_key_hash` (config.py) + extends it
        with entropy checks analogous to password complexity requirements.
        """
        raw = v.get_secret_value()
        if not raw:
            # Empty = "admin key not configured" sentinel; 401 returned at runtime
            return v
        if raw.upper().startswith("REPLACE_ME"):
            raise ValueError(
                "admin_api_key appears to be a placeholder (starts with 'REPLACE_ME'). "
                "Generate a real key with: openssl rand -hex 32"
            )
        if len(raw) < 32:
            raise ValueError(
                f"admin_api_key must be at least 32 characters (got {len(raw)}). "
                "Generate a real key with: openssl rand -hex 32"
            )
        if raw.isalpha():
            raise ValueError(
                "admin_api_key must not be entirely alphabetic (no entropy). "
                "Generate a real key with: openssl rand -hex 32"
            )
        if raw.isdigit():
            raise ValueError(
                "admin_api_key must not be entirely numeric (no entropy). "
                "Generate a real key with: openssl rand -hex 32"
            )
        return v

    # ------------------------------------------------------------------
    # Risk defaults (overridable per-run)
    # ------------------------------------------------------------------
    default_max_open_positions: int = Field(default=3, ge=1, le=20)
    default_per_trade_risk_pct: float = Field(
        default=0.01, gt=0.0, le=0.05, description="Fraction of equity risked per trade (0.01 = 1%)"
    )
    default_max_daily_loss_pct: float = Field(
        default=0.05, gt=0.0, le=0.25, description="Max daily loss as fraction of equity before halt"
    )
    default_max_drawdown_pct: float = Field(
        default=0.15, gt=0.0, le=0.50, description="Max drawdown before circuit breaker fires"
    )

    # ------------------------------------------------------------------
    # ML Auto-Retraining (Sprint 23)
    # ------------------------------------------------------------------
    ml_auto_retrain: bool = Field(
        default=False,
        description=(
            "Master switch for automatic model retraining. "
            "false = RetrainingService does not start (safe default). "
            "true = RetrainingService polls trade counts and retrains when threshold met. "
            "Follows the same safety-first convention as enable_live_trading."
        ),
    )
    ml_min_trades_for_retrain: int = Field(
        default=50,
        ge=10,
        le=10000,
        description=(
            "Minimum number of new closed trades since last training required "
            "to trigger automatic retraining. 50 provides ~15-20 samples per class "
            "with a typical 40/30/30 label distribution."
        ),
    )
    ml_min_accuracy_threshold: float = Field(
        default=0.38,
        gt=0.0,
        le=1.0,
        description=(
            "Minimum test-set accuracy for a retrained model to be activated. "
            "0.38 is 5% above the 0.33 random baseline for a 3-class classifier. "
            "Models below this threshold are saved but not activated."
        ),
    )
    ml_max_model_versions: int = Field(
        default=5,
        ge=1,
        le=50,
        description=(
            "Maximum number of model versions kept on disk and in the DB "
            "per (symbol, timeframe) pair. Older versions are pruned after "
            "each successful retraining. The active model is never pruned."
        ),
    )
    ml_retrain_interval_minutes: int = Field(
        default=60,
        ge=5,
        le=1440,
        description=(
            "How often (in minutes) RetrainingService polls the database for "
            "new trade counts. The service sleeps for this interval before each "
            "check. Default 60 minutes (once per hour)."
        ),
    )

    # ------------------------------------------------------------------
    # Data retention
    # ------------------------------------------------------------------
    equity_snapshot_retention_days: int = Field(
        default=90,
        ge=1,
        le=365,
        description="Days to keep raw equity snapshots before pruning "
                    "(checked daily). paper/live runs: snapshots whose timestamp "
                    "is older than this are deleted. backtest runs: ALL of a "
                    "run's snapshots are deleted once the run's created_at is "
                    "older than this (simulated snapshot timestamps are ignored). "
                    "Any other run mode is never pruned.",
    )
    idempotency_key_ttl_hours: int = Field(
        default=24,
        ge=1,
        le=168,
        description=(
            "WP7.0 (SY-70-14): hours an idempotency_keys row survives before "
            "the daily prune loop deletes it. The staleness clock is "
            "updated_at, not created_at (a just-reclaimed row must not look "
            "permanently stale)."
        ),
    )
    idempotency_stale_after_seconds: int = Field(
        default=240,
        ge=150,
        le=3600,
        description=(
            "WP7.0 (SY-70-10): seconds an idempotency_keys row may sit "
            "'in_progress' before a retry with the same key is allowed to "
            "reconcile/reclaim it (case 8). 150 is above the UI's 120s poll "
            "timeout so a client-side timeout never races a legitimate "
            "in-flight request. Tests may set this as low as 1s."
        ),
    )
    max_run_duration_hours: int = Field(
        default=168,  # 7 days
        ge=1,
        le=8760,  # 1 year
        description=(
            "Maximum duration in hours that a paper or live run may remain active "
            "before it is automatically stopped.  When the timeout fires, the engine "
            "stop event is set and the run transitions to 'stopped' via the normal "
            "finally-block path (incremental flush + DB status update).  "
            "Default 168 h = 7 days.  Override with MAX_RUN_DURATION_HOURS env var."
        ),
    )
    # AR-006 (Sprint 45): concurrency cap on simultaneously-running paper +
    # live engines.  Each active run consumes DB connection-pool slots
    # (incremental flush every 30 s) plus CCXT rate-limit budget; an
    # unbounded number of runs can exhaust the pool and starve health
    # checks.  Default 20 leaves comfortable headroom above the typical
    # operator workload (~5 concurrent) while staying well below the
    # db_pool_size + db_max_overflow ceiling.
    max_concurrent_runs: int = Field(
        default=20,
        ge=1,
        le=100,
        description=(
            "Hard cap on simultaneously-running paper + live engines. "
            "POST /api/v1/runs returns 503 when the active count is at "
            "or above this limit.  Backtest runs (which complete "
            "synchronously inside the POST handler) are NOT counted."
        ),
    )

    # CF-97-32 (UQ-97-7): a per-server size cap for backtest and optimize requests, in
    # bar-symbols (ceil((end - start) / timeframe) * symbols), the unit of the CF-26-84
    # operator rule.  The code ceiling MAX_BACKTEST_BARS (500k) stays the hard bound.
    job_max_bar_symbols: int = Field(
        default=50_000,
        ge=1,
        le=100_000,
        description=(
            "Largest backtest or optimize request, in bar-symbols, this server accepts; a larger "
            "one is refused with 422 job_too_large before any fetch.  Default 50000 is the "
            "CF-26-84 T2 limit next to a live run; up to 100000, the CF-26-84 T2 upper bound, "
            "is allowed as a per-host override.  With a live run present the API limits "
            "research to 50000 itself."
        ),
    )

    # ------------------------------------------------------------------
    # Paper->Live Promotion Gate (Sprint 50 Cycle 5)
    # ------------------------------------------------------------------
    min_paper_trades_for_promotion: int = Field(
        default=50,
        ge=1,
        le=10_000,
        description=(
            "Minimum number of closed trades a paper run must have accumulated "
            "before it is eligible for promotion to live trading.  "
            "This is a data-volume readiness threshold only -- performance "
            "acceptability (Sharpe, drawdown) is left to the operator.  "
            "Override with MIN_PAPER_TRADES_FOR_PROMOTION env var."
        ),
    )
    min_paper_runtime_days: float = Field(
        default=7.0,
        gt=0.0,
        le=365.0,
        description=(
            "Minimum runtime in fractional days a paper run must have completed "
            "before it is eligible for promotion to live trading.  "
            "7.0 days (one full calendar week) ensures the paper run has been "
            "exposed to weekend liquidity conditions and at least one full "
            "market-open/close cycle.  "
            "Override with MIN_PAPER_RUNTIME_DAYS env var."
        ),
    )

    # ------------------------------------------------------------------
    # Walk-Forward OOS Model Activation Gate (Sprint 50 Cycle 6)
    # The gate metric is now a REALIZED out-of-sample trading Sharpe computed by
    # a per-fold BacktestRunner mini-backtest (net of the platform default
    # trading.costs.CostProfile fees + slippage, WP2.1). It REPLACES the Cycle-5
    # directional z-score proxy.
    # ------------------------------------------------------------------
    min_oos_skill_score: float = Field(
        default=1.0,
        ge=0.0,
        le=5.0,
        description=(
            "Minimum median realized OOS trading Sharpe (net of the default "
            "CostProfile fees + slippage, WP2.1) across walk-forward folds required to "
            "activate a model version via PUT /ml/models/{id}/activate.  "
            "Default 1.0 -- a realized annualised Sharpe of 1.0 on the "
            "out-of-sample window is a conventional floor for a deployable "
            "strategy.  Computed as the MEDIAN per-fold OOS Sharpe during "
            "POST /ml/train (Sprint 50 Cycle 6).  "
            "Models trained before Sprint 50 Cycle 5 have "
            "walk_forward_oos_skill_score=NULL and pass the gate by default "
            "(operator is warned in the response).  Legacy Cycle-5 models tagged "
            "metric_type=directional_zscore_proxy are not comparable to this "
            "realized-Sharpe threshold and also pass with a retrain warning.  "
            "Set to 0.0 to disable the gate (allow all models).  "
            "Override with MIN_OOS_SKILL_SCORE env var."
        ),
    )
    min_worst_fold_skill_score: float = Field(
        default=0.0,
        ge=-10.0,
        le=5.0,
        description=(
            "Minimum OOS directional z-score skill score for the WORST individual "
            "walk-forward fold.  A model may pass the median deflated skill score gate "
            "but still be blocked if even one fold is catastrophic (below this floor). "
            "Default 0.0 -- the worst fold must at least break even. "
            "Set to a negative value to allow some catastrophic folds. "
            "Override with MIN_WORST_FOLD_SKILL_SCORE env var."
        ),
    )
    min_trades_per_fold: int = Field(
        default=5,
        ge=1,
        le=1000,
        description=(
            "Minimum number of REALIZED closed OOS round-trip trades required in "
            "EVERY walk-forward fold for the OOS Sharpe metrics to be considered "
            "statistically meaningful (Sprint 50 Cycle 6). "
            "5 is the MVP floor: at prediction_threshold=0.60 over ~120-bar OOS "
            "folds a 10-feature RandomForest produces few closed round-trips, so a "
            "higher floor (e.g. 20) would mark most real models "
            "'insufficient_oos_samples' and block activation. "
            "If any fold produces fewer trades than this threshold, the model "
            "activation gate returns 'insufficient_oos_samples' (distinct from "
            "'oos_skill_below_min') so the operator knows to train on more bars "
            "or reduce num_wf_folds rather than improve the strategy. "
            "Override with MIN_TRADES_PER_FOLD env var."
        ),
    )
    # Sprint 50 Cycle 6 (B1): per-fold max-drawdown floor.
    max_fold_drawdown: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description=(
            "Maximum tolerated per-fold out-of-sample max drawdown (decimal "
            "fraction, e.g. 0.25 = 25%) for model activation.  If ANY walk-forward "
            "fold's OOS backtest had a max drawdown greater than this floor, the "
            "activation gate rejects with reason 'fold_drawdown_exceeds_floor'.  "
            "This catches models whose median OOS Sharpe is acceptable but that "
            "suffer a catastrophic drawdown in at least one regime.  Applied after "
            "the insufficient-samples and skill checks.  Set to 1.0 to disable. "
            "Override with MAX_FOLD_DRAWDOWN env var."
        ),
    )
    wf_num_folds: int = Field(
        default=5,
        ge=2,
        le=20,
        description=(
            "Number of walk-forward folds used by POST /ml/train to compute "
            "the OOS Sharpe gate value.  Minimum 2 (degenerate single-fold "
            "would be in-sample only).  Default 5 gives a reasonable "
            "train_fraction=0.7 with 5 equal test windows.  "
            "Override with WF_NUM_FOLDS env var."
        ),
    )

    # ------------------------------------------------------------------
    # Telegram alerts (optional)
    # ------------------------------------------------------------------
    telegram_bot_token: SecretStr | None = Field(
        default=None,
        description="Telegram Bot API token for alerts (from @BotFather) -- never logged",
    )
    telegram_chat_id: str | None = Field(
        default=None,
        description="Telegram chat/group ID to send alerts to",
    )

    # ------------------------------------------------------------------
    # External market signal API keys (Sprint 37)
    # ------------------------------------------------------------------
    # SEC-001 (Sprint 43): both keys use SecretStr so they don't leak into
    # settings.model_dump(), debug repr, or accidental logging — same
    # treatment as the other secrets in this Settings class (api_key_hash,
    # database_url, exchange_api_*).  Call-sites must use .get_secret_value().
    fred_api_key: SecretStr | None = Field(
        default=None,
        description=(
            "FRED (Federal Reserve Economic Data) API key. "
            "Register for free at https://fred.stlouisfed.org/docs/api/api_key.html. "
            "When set, enables macro yield-curve signal injection into MultiTimeframeContext. "
            "When None (default), FRED signals are disabled."
        ),
    )
    whale_alert_api_key: SecretStr | None = Field(
        default=None,
        description=(
            "Whale Alert API key for on-chain large transaction monitoring. "
            "Register at https://whale-alert.io/. "
            "When set, enables whale net flow signal injection into MultiTimeframeContext. "
            "When None (default), Whale Alert signals are disabled."
        ),
    )

    # ------------------------------------------------------------------
    # Validators
    # ------------------------------------------------------------------
    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, v: SecretStr) -> SecretStr:
        raw = v.get_secret_value()
        if not raw.startswith("postgresql+asyncpg://"):
            raise ValueError(
                "database_url must use the 'postgresql+asyncpg://' scheme for async support"
            )
        return v

    @field_validator("live_exit_check_interval_s", mode="before")
    @classmethod
    def validate_live_exit_check_interval(cls, v: object) -> object:
        """WP1.3b-b: 0 (off) or an integer in 60..3600; ``bool`` and non-integral
        values are rejected at startup (pydantic's lax int mode would coerce them)."""
        from trading.exit_config import ExitConfigError, resolve_exit_check_interval

        if isinstance(v, str):
            text = v.strip()
            try:
                v = int(text)
            except ValueError as exc:
                raise ValueError(
                    "live_exit_check_interval_s must be 0 or an integer 60..3600"
                ) from exc
        try:
            resolve_exit_check_interval(
                v,
                mode="paper",
                timeframe_s=1,
                is_smoke=False,
                has_protective_exit=False,
            )
        except ExitConfigError as exc:
            raise ValueError(
                "live_exit_check_interval_s must be 0 (off) or an integer 60..3600"
            ) from exc
        return v

    @field_validator("api_key_hash", "api_key_hash_secondary")
    @classmethod
    def validate_api_key_hash(cls, v: str) -> str:
        """Validate that api_key_hash[_secondary] is empty or a valid SHA-256 hex digest."""
        if v and len(v) != 64:
            raise ValueError(
                "api_key_hash must be a 64-character SHA-256 hex digest. "
                "Generate with: echo -n 'my-key' | sha256sum"
            )
        if v and not all(c in "0123456789abcdef" for c in v.lower()):
            raise ValueError(
                "api_key_hash must contain only hexadecimal characters (0-9, a-f)"
            )
        return v.lower()  # Normalise to lowercase for consistent comparison

    @model_validator(mode="after")
    def _validate_api_key_hashes_differ(self) -> "Settings":
        """SEC-003: primary and secondary hashes must differ when both set.

        Identical hashes are a no-op rotation that just confuses the
        operator — fail loudly at startup so the misconfiguration cannot
        slip into production.
        """
        if (
            self.api_key_hash
            and self.api_key_hash_secondary
            and self.api_key_hash == self.api_key_hash_secondary
        ):
            raise ValueError(
                "api_key_hash and api_key_hash_secondary must be different "
                "hashes — identical values defeat the purpose of a rotation "
                "window (SEC-003)."
            )
        return self

    @model_validator(mode="after")
    def _validate_production_posture(self) -> Settings:
        """CF-97-37: refuse to start in production with a weak auth posture.

        Messages are fixed text and never include a value (hide_input_in_errors).
        The weak-hash check is a denylist of well-known digests, not an entropy
        test.  There is deliberately no flag that lets production run open.
        """
        if self.environment != "production":
            return self
        hashes = [h for h in (self.api_key_hash, self.api_key_hash_secondary) if h]
        admin = self.admin_api_key.get_secret_value()
        admin_hash = hashlib.sha256(admin.encode()).hexdigest() if admin else ""
        problems = [
            msg
            for failed, msg in (
                (not self.require_api_auth, "require_api_auth must be true"),
                (not self.api_key_hash, "api_key_hash must be set"),
                (any(h in _WEAK_API_KEY_HASHES for h in hashes), "an api key hash is weak"),
                (
                    bool(admin_hash) and any(hmac.compare_digest(admin_hash, h) for h in hashes),
                    "admin_api_key must differ from the api key",
                ),
                (not self.rate_limit_enabled, "rate_limit_enabled must be true"),
                (self.debug, "debug must be false"),
            )
            if failed
        ]
        if problems:
            raise ValueError("environment=production refused: " + "; ".join(problems))
        return self



@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the singleton Settings instance.

    Uses lru_cache so the .env file is parsed exactly once per process.
    In tests, call get_settings.cache_clear() before patching env vars.
    """
    return Settings()


# ---------------------------------------------------------------------------
# CF-36: exact-match log redaction registry
# ---------------------------------------------------------------------------

#: Plain ``str`` fields that hold secret-derived material (hashes of the client
#: API keys).  Everything typed ``SecretStr`` is discovered from the model.
_PLAIN_SECRET_FIELDS: tuple[str, ...] = ("api_key_hash", "api_key_hash_secondary")

#: ``SecretStr`` fields whose value needs a non-default registration kind.
_SECRET_KINDS: dict[str, str] = {
    "database_url": "url",  # register the password component only
    "redis_url": "url",
    "telegram_bot_token": "telegram",  # also the secret half after ':'
    "exchange_api_secret": "pem",  # may be a PEM / base64 body
}


def iter_settings_secrets(settings: Settings) -> list[tuple[str, str, str]]:
    """Return ``(field_name, raw_value, kind)`` for every non-empty secret field.

    Single source of truth shared by :func:`register_settings_secrets` and the
    deploy self-check (``python -m api.log_hygiene_check``).  Callers must never
    log the returned values.
    """
    out: list[tuple[str, str, str]] = []
    for name in type(settings).model_fields:
        raw = getattr(settings, name, None)
        if isinstance(raw, SecretStr):
            value = raw.get_secret_value()
        elif name in _PLAIN_SECRET_FIELDS and isinstance(raw, str):
            value = raw
        else:
            continue
        if value and value.strip():
            out.append((name, value, _SECRET_KINDS.get(name, "plain")))
    return out


def _sqlalchemy_dsn_password(dsn: str) -> str | None:
    """The password exactly as SQLAlchemy (and so asyncpg) will use it, or ``None``.

    CF-36 SEC-07: ``urlsplit`` and SQLAlchemy disagree about a raw ``/``, ``#`` or
    ``?`` in a DSN password (SQLAlchemy accepts them), so the generic ``kind="url"``
    registration can pick a wrong prefix.  ``redaction.py`` stays stdlib-only, hence
    the SQLAlchemy lookup lives here.  Never raises and never reports the error
    (``make_url`` messages can echo the DSN).
    """
    try:
        from sqlalchemy.engine import make_url

        password = make_url(dsn).password
    except Exception:  # malformed DSN: nothing extra to register
        return None
    return password if isinstance(password, str) and password.strip() else None


def register_settings_secrets(settings: Settings) -> int:
    """Register every configured secret for exact-match log redaction (R-09).

    Called from the API lifespan immediately after ``configure_logging`` and
    before the first application log line.  ``Settings`` is the primary source
    (it also reads ``.env`` / ``.env.local`` files, whose values are not in
    ``os.environ``); ``configure_logging`` registers the environment as a
    fallback.  Logs only field names and a variant count, never a value or a
    length.  Returns the number of variants added.
    """
    import structlog

    from common.redaction import register_secret, secret_skip_reason

    log = structlog.get_logger(__name__)
    total = 0
    registered: list[str] = []
    skipped: list[tuple[str, str]] = []
    for name, value, kind in iter_settings_secrets(settings):
        added = register_secret(value, name=name, kind=kind)
        if name == "database_url":
            # SEC-07: also the password as SQLAlchemy parses it (plain registration)
            dsn_password = _sqlalchemy_dsn_password(value)
            if dsn_password:
                added += register_secret(dsn_password, name=name, kind="plain")
        total += added
        if added:
            registered.append(name)
        else:
            reason = secret_skip_reason(value, kind)
            if reason is not None:
                skipped.append((name, reason))
    log.info(
        "log_redaction.secrets_registered",
        fields=sorted(registered),
        variants=total,
    )
    for name, reason in sorted(skipped):
        log.warning("log_redaction.secret_not_registered", field=name, reason=reason)
    return total


def warn_ignored_cost_profile_env(environ: Mapping[str, str] | None = None) -> list[str]:
    """WP2.1 (SY-21-02): warn that a cost-profile environment variable is IGNORED.

    The default cost profile is the reviewed code constant
    ``trading.costs.DEFAULT_COST_PROFILE_ID``; no environment variable (not
    ``DEFAULT_COST_PROFILE``, not any name containing ``COST_PROFILE``) can
    change it, so an operator must not believe one does.  Logs ONE warning
    ``cost_profile.env_ignored`` carrying the variable NAMES only (never a
    value) and returns the names.  ``Settings`` deliberately has no cost field.
    """
    import os

    import structlog

    source: Mapping[str, str] = os.environ if environ is None else environ
    names = sorted(name for name in source if "COST_PROFILE" in name.upper())
    if names:
        structlog.get_logger(__name__).warning(
            "cost_profile.env_ignored",
            names=names,
            msg=(
                "Cost-profile environment variables are ignored: the default is a "
                "reviewed code constant (trading.costs.DEFAULT_COST_PROFILE_ID)."
            ),
        )
    return names
