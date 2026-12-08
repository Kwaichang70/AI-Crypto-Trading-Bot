"""tests/unit/conftest.py: the unit harness is hermetic (CF-97-86, RK-7607).

No test under ``tests/unit`` may open a TCP connection, resolve an outside name or build a real
database engine. Several files drive the real FastAPI lifespan through the shared HTTP harness of
``tests/integration/test_wp21_cost_api.py``; the lifespan reads the kill switch and runs recovery
against ``127.0.0.1:5432``. With a database listening there, those tests would use it.

Two layers, both autouse:

* the engine the application builds (``api.db.session``) gets an ``async_creator`` that refuses
  every connection with ``ConnectionRefusedError``, the error a closed port gave before, so the
  lifespan degrades exactly as it did, without a socket;
* ``socket.connect`` / ``connect_ex`` / ``getaddrinfo`` and ``Engine.__init__`` are guarded. A
  forbidden attempt raises, is recorded, and FAILS the test at teardown even if the code under test
  swallows the exception. Database ports are never allowed, not even for the allow-lists below.
"""

from __future__ import annotations

import contextlib
import ipaddress
import socket
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

DB_PORTS = frozenset({1433, 3306, 5432, 5433, 6379, 6432, 27017, 55432})  # 55432: scratch cluster
#: removed from every unit test's environment (a test that needs one sets it itself, afterwards)
STRIPPED_ENV = (
    "DATABASE_URL",
    "CONTEXT_STORE_TEST_DATABASE_URL",
    "OHLCV_STORE_TEST_DATABASE_URL",
    "MIGRATION_TEST_DATABASE_URL",
    "PGHOST",
    "PGPORT",
    "PGUSER",
    "PGPASSWORD",
    "PGDATABASE",
    "PGSERVICE",
    "PGPASSFILE",
)
THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]
LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})

#: file -> reason. Loopback connects to a NON-database port only.
ALLOW_LOOPBACK = {
    "test_cf2401_poller.py": "serves the provider-fetch tests from an in-process loopback server",
}
#: file -> reason. Building an engine for a non-sqlite URL (nothing connects).
ALLOW_ENGINE = {
    "test_cf36_dsn.py": "reads a DSN password back from an engine built from it; no connection",
}


class State:
    def __init__(self) -> None:
        self.violations: list[str] = []
        self.file = ""
        self.engine_ok = 0


STATE = State()


class HermeticityViolation(Exception):
    """Raised, and recorded, when a unit test reaches for a database or the network."""


def _call_site() -> str:
    """The innermost frame that is neither this file nor library code: the offender (no source)."""
    for frame in reversed(traceback.extract_stack()):
        path = Path(frame.filename)
        if path == THIS_FILE or "/lib/python" in frame.filename:
            continue
        shown = path.relative_to(REPO_ROOT) if REPO_ROOT in path.parents else Path(path.name)
        return f"{shown}:{frame.lineno}"
    return "?"


def _record(message: str) -> HermeticityViolation:
    message = f"{message} at {_call_site()}"
    STATE.violations.append(message)
    return HermeticityViolation(message)


def _check_address(address: object) -> None:
    if not (isinstance(address, tuple) and address):
        return  # AF_UNIX path: local only
    host, port = str(address[0]), address[1] if len(address) > 1 else 0
    if port in DB_PORTS:
        raise _record(f"connect to a database port ({host}:{port})")
    if host in LOOPBACK and STATE.file in ALLOW_LOOPBACK:
        return
    raise _record(f"TCP connect to {host}:{port} (allow-listed files: {sorted(ALLOW_LOOPBACK)})")


def _is_name(host: object) -> bool:
    if not isinstance(host, str) or host in LOOPBACK:
        return False
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return True
    return False


@contextlib.contextmanager
def engine_allowed() -> Iterator[None]:
    STATE.engine_ok += 1
    try:
        yield
    finally:
        STATE.engine_ok -= 1


async def _refuse_connection() -> Any:
    raise ConnectionRefusedError(111, "database connections are disabled in tests/unit (CF-97-86)")


@pytest.fixture(autouse=True)
def _hermetic_unit_harness(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Any:
    from sqlalchemy.engine import Engine

    from api.db import session as db_session

    for name in STRIPPED_ENV:
        monkeypatch.delenv(name, raising=False)
    STATE.violations = []
    STATE.file = request.node.path.name
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_getaddrinfo, real_engine_init = socket.getaddrinfo, Engine.__init__
    real_create = db_session.create_async_engine

    def connect(self: socket.socket, address: Any) -> Any:
        _check_address(address)
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> Any:
        _check_address(address)
        return real_connect_ex(self, address)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if _is_name(host):
            raise _record(f"name lookup of {host}") from None
        return real_getaddrinfo(host, *args, **kwargs)

    # The parameter list mirrors Engine.__init__: SQLAlchemy reads it to split create_engine()'s
    # keyword arguments, so a (*args, **kwargs) wrapper would make it reject echo and the like.
    def engine_init(
        self: Any,
        pool: Any,
        dialect: Any,
        url: Any,
        logging_name: Any = None,
        echo: Any = None,
        query_cache_size: int = 500,
        execution_options: Any = None,
        hide_parameters: bool = False,
    ) -> None:
        if not (STATE.engine_ok or str(url).startswith("sqlite") or STATE.file in ALLOW_ENGINE):
            raise _record(f"real engine for {getattr(url, 'drivername', '?')}")
        real_engine_init(
            self, pool, dialect, url, logging_name, echo, query_cache_size, execution_options,
            hide_parameters,
        )  # fmt: skip

    def refusing_engine(url: Any, **kwargs: Any) -> Any:
        with engine_allowed():
            return real_create(url, async_creator=_refuse_connection, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    monkeypatch.setattr(Engine, "__init__", engine_init)
    monkeypatch.setattr(db_session, "create_async_engine", refusing_engine)
    monkeypatch.setattr(db_session, "_engine", None)
    monkeypatch.setattr(db_session, "_session_factory", None)
    yield
    found, STATE.violations = STATE.violations, []
    if found:
        pytest.fail("tests/unit must be hermetic (CF-97-86): " + "; ".join(found), pytrace=False)
