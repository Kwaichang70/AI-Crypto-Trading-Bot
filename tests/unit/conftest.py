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

Known limits (SE-9786-02, SE-9797-02): subprocesses, raw ``_socket``, UDP and ``gethostbyname`` are
not guarded; the guard exists only while a test's fixture is active, so a connect at import time or
from a thread between tests is not seen; and a ``get_settings()`` call at import time caches values
read before the fixture strips the environment (the fixture clears that cache for every test).
"""

from __future__ import annotations

import contextlib
import ipaddress
import os
import socket
import traceback
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import BaseSettings
from sqlalchemy.engine import base as engine_base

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
    "PGHOSTADDR",
    "PGSERVICEFILE",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
)
THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]
UNIT_DIR = THIS_FILE.parent
LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})

#: path relative to tests/unit -> reason. Loopback connects, only to a port the test itself serves
#: (a ``listen`` on it was seen in this test), and never to a database port.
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
        self.served: set[int] = set()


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
        with contextlib.suppress(TypeError, ValueError):  # AF_UNIX: local, not Postgres
            raw = os.fsencode(address)  # type: ignore[arg-type]
            if b".s.PGSQL" in raw or b".s.PGSQL" in os.path.realpath(raw):  # also via a symlink
                raise _record("connect to a Postgres Unix socket")
        return
    host, port = str(address[0]), address[1] if len(address) > 1 else 0
    if port in DB_PORTS:
        raise _record(f"connect to a database port ({host}:{port})")
    if host in LOOPBACK and STATE.file in ALLOW_LOOPBACK and port in STATE.served:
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


class GuardedEngine(engine_base.Engine):
    """``Engine`` that refuses a real (non-sqlite) engine. ``**kwargs`` keeps SQLAlchemy reading the
    keyword names from the base class, so the signature is not mirrored (CR2-9786-06)."""

    def __init__(self, pool: Any, dialect: Any, url: Any, **kwargs: Any) -> None:
        if not (STATE.engine_ok or str(url).startswith("sqlite") or STATE.file in ALLOW_ENGINE):
            raise _record(f"real engine for {getattr(url, 'drivername', '?')}")
        super().__init__(pool, dialect, url, **kwargs)


def _file_key(path: Path) -> str:
    """Allow-list key: the path relative to tests/unit; a file outside it keys by its full path."""
    return path.relative_to(UNIT_DIR).as_posix() if UNIT_DIR in path.parents else str(path)


def _settings_classes(base: type = BaseSettings) -> Iterator[type]:
    for sub in base.__subclasses__():
        yield sub
        yield from _settings_classes(sub)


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
    from api.config import get_settings
    from api.db import session as db_session

    for name in STRIPPED_ENV:
        monkeypatch.delenv(name, raising=False)
    for cls in _settings_classes():  # no .env or .env.local reaches a Settings class
        if cls.model_config.get("env_file"):
            monkeypatch.setitem(cls.model_config, "env_file", None)
    get_settings.cache_clear()
    STATE.violations = []
    STATE.served = set()
    STATE.file = _file_key(request.node.path)
    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    real_listen = socket.socket.listen
    real_create = db_session.create_async_engine

    def connect(self: socket.socket, address: Any) -> Any:
        _check_address(address)
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> Any:
        _check_address(address)
        return real_connect_ex(self, address)

    def listen(self: socket.socket, *args: Any) -> Any:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            STATE.served.add(self.getsockname()[1])  # a port this test serves itself
        return real_listen(self, *args)

    def guarded_lookup(real: Any) -> Any:
        def lookup(host: Any, *args: Any, **kwargs: Any) -> Any:
            if _is_name(host):
                raise _record(f"name lookup of {host}") from None
            return real(host, *args, **kwargs)

        return lookup

    def refusing_engine(url: Any, **kwargs: Any) -> Any:
        with engine_allowed():
            return real_create(url, async_creator=_refuse_connection, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket.socket, "listen", listen)
    for lookup_name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex"):
        monkeypatch.setattr(socket, lookup_name, guarded_lookup(getattr(socket, lookup_name)))
    monkeypatch.setattr(engine_base, "Engine", GuardedEngine)  # create_engine reads base.Engine
    monkeypatch.setattr(db_session, "create_async_engine", refusing_engine)
    monkeypatch.setattr(db_session, "_engine", None)
    monkeypatch.setattr(db_session, "_session_factory", None)
    yield
    get_settings.cache_clear()
    found, STATE.violations = STATE.violations, []
    if found:
        pytest.fail("tests/unit must be hermetic (CF-97-86): " + "; ".join(found), pytrace=False)
