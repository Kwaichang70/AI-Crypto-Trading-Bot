"""CF-97-86: the guard in ``tests/unit/conftest.py`` catches what it claims to catch.

Each in-process test plants an offender, expects the guard to raise, then clears the recorded
violation (otherwise the guard would fail the test, which is its job for every other test).
"""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import URL
from sqlalchemy.ext.asyncio import create_async_engine

from tests.unit import conftest as guard

ROOT = Path(__file__).resolve().parents[2]


def _consume() -> list[str]:
    found, guard.STATE.violations = guard.STATE.violations, []
    return found


@pytest.mark.parametrize("port", sorted(guard.DB_PORTS))
def test_cf9786_a_connect_to_a_database_port_is_refused_and_recorded(port: int) -> None:
    for connect in ("connect", "connect_ex"):
        with socket.socket() as sock, pytest.raises(guard.HermeticityViolation):
            getattr(sock, connect)(("127.0.0.1", port))
    assert len(_consume()) == 2


def test_cf9786_a_connect_to_an_outside_host_is_refused_and_recorded() -> None:
    with socket.socket() as sock, pytest.raises(guard.HermeticityViolation):
        sock.connect(("203.0.113.7", 443))
    assert "203.0.113.7:443" in _consume()[0]


def test_cf9786_a_loopback_port_is_refused_unless_the_file_is_allow_listed() -> None:
    with socket.socket() as sock, pytest.raises(guard.HermeticityViolation):
        sock.connect(("127.0.0.1", 8123))
    assert _consume()
    assert guard.STATE.file not in guard.ALLOW_LOOPBACK  # this file is not on the list


def test_cf9786_a_name_lookup_is_refused_but_localhost_and_literals_pass() -> None:
    with pytest.raises(guard.HermeticityViolation):
        socket.getaddrinfo("api.example.invalid", 443)
    assert "api.example.invalid" in _consume()[0]
    assert socket.getaddrinfo("localhost", 80) and socket.getaddrinfo("127.0.0.1", 80)
    assert _consume() == []


def test_cf9786_a_real_engine_is_refused_and_recorded() -> None:
    for build in (
        lambda: create_async_engine("postgresql+asyncpg://u:p@db.example.invalid/x"),
        lambda: create_async_engine(URL.create("postgresql+asyncpg", host="db.example.invalid")),
    ):
        with pytest.raises(guard.HermeticityViolation):
            build()
    found = _consume()
    assert len(found) == 2 and all("real engine" in f for f in found)


def test_cf9786_an_in_memory_sqlite_engine_is_allowed() -> None:
    create_engine("sqlite://").dispose()
    assert _consume() == []


def test_cf9786_the_application_engine_refuses_every_connection_without_a_socket() -> None:
    from api.db.session import get_engine

    engine = get_engine()

    async def attempt() -> None:
        async with engine.connect():
            pass

    with pytest.raises(ConnectionRefusedError, match="disabled in tests/unit"):
        asyncio.run(attempt())
    assert _consume() == []


def test_cf9786_the_allow_lists_are_short_and_each_has_a_reason() -> None:
    for table in (guard.ALLOW_LOOPBACK, guard.ALLOW_ENGINE):
        assert len(table) <= 3
        assert all(name.startswith("test_") and len(reason) > 20 for name, reason in table.items())
    assert not guard.DB_PORTS & {8123}


def test_cf9786_an_allow_listed_file_may_use_loopback_but_never_a_database_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(guard.STATE, "file", next(iter(guard.ALLOW_LOOPBACK)))
    with socket.socket() as sock:
        with pytest.raises(OSError) as refused:  # the OS answers: nothing listens on this port
            sock.connect(("127.0.0.1", 8123))
        assert not isinstance(refused.value, guard.HermeticityViolation)
    assert _consume() == []
    with socket.socket() as sock, pytest.raises(guard.HermeticityViolation):
        sock.connect(("127.0.0.1", 5432))
    assert len(_consume()) == 1


def test_cf9786_the_engine_singleton_is_set_by_the_application() -> None:
    from api.db import session as db_session

    assert db_session._engine is None
    db_session.get_engine()
    assert db_session._engine is not None


def test_cf9786_the_engine_singleton_does_not_leak_into_the_next_test() -> None:
    from api.db import session as db_session

    assert db_session._engine is None and db_session._session_factory is None


PLANTED = textwrap.dedent(
    """
    import socket

    def test_swallowed_database_connect():
        try:
            socket.socket().connect(("127.0.0.1", 5432))
        except OSError:
            pass  # the code under test hides the failure: the guard must still fail the test

    def test_clean():
        assert 1 + 1 == 2
    """
)


def test_cf9786_a_planted_offender_fails_even_when_the_error_is_swallowed(tmp_path: Path) -> None:
    (tmp_path / "test_planted.py").write_text(PLANTED, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), *sys.path])}
    done = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.unit.conftest",
            "-o",
            "addopts=",
            "-q",
            "--rootdir",
            str(tmp_path),
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert done.returncode == 1, done.stdout[-800:]
    assert "tests/unit must be hermetic (CF-97-86)" in done.stdout
    assert "database port (127.0.0.1:5432)" in done.stdout
    assert "1 passed" in done.stdout and "1 error" in done.stdout
