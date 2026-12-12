"""CF-97-86: the guard in ``tests/unit/conftest.py`` catches what it claims to catch.

Each in-process test plants an offender, expects the guard to raise, then clears the recorded
violation (otherwise the guard would fail the test, which is its job for every other test).
"""

from __future__ import annotations

import ast
import asyncio
import os
import re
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


def _closed_loopback_port() -> int:
    """An ephemeral loopback port that was just free (bound, then closed), never a database port."""
    while True:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port: int = probe.getsockname()[1]
        if port not in guard.DB_PORTS:
            return port


def _consume() -> list[str]:
    found, guard.STATE.violations = guard.STATE.violations, []
    return found


EXPECTED_DB_PORTS = (1433, 3306, 5432, 5433, 6379, 6432, 27017, 55432)  # 55432: the scratch cluster


def test_cf9797_the_database_port_set_is_the_expected_literal() -> None:
    assert guard.DB_PORTS == frozenset(EXPECTED_DB_PORTS)  # dropping or adding a port must be seen


@pytest.mark.parametrize("port", EXPECTED_DB_PORTS)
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


def test_cf9797_a_url_that_merely_contains_sqlite_is_not_a_sqlite_engine() -> None:
    for url in (
        "postgresql+asyncpg://sqlite.example.invalid/x",
        "postgresql+asyncpg://u:p@db.example.invalid/sqlite",
    ):
        with pytest.raises(guard.HermeticityViolation):
            create_async_engine(url)
    assert len(_consume()) == 2


def test_cf9786_an_in_memory_sqlite_engine_is_allowed() -> None:
    create_engine("sqlite://", echo=False, hide_parameters=True).dispose()  # keywords flow through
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


def test_cf9786_an_allow_listed_file_may_use_loopback_only_to_a_port_it_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(guard.STATE, "file", next(iter(guard.ALLOW_LOOPBACK)))
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)  # the guard records this port as served by this test
        with socket.socket() as client:
            client.connect(("127.0.0.1", server.getsockname()[1]))
    assert _consume() == []
    for port in (_closed_loopback_port(), 5432, 55432):  # not served, or a database port
        with socket.socket() as sock, pytest.raises(guard.HermeticityViolation):
            sock.connect(("127.0.0.1", port))
    assert len(_consume()) == 3


def test_cf9786_the_engine_singleton_is_set_by_the_application() -> None:
    from api.db import session as db_session

    assert db_session._engine is None and db_session._session_factory is None
    db_session.get_session_factory()  # builds the engine and the factory
    assert db_session._engine is not None and db_session._session_factory is not None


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


def _run_child(
    tmp_path: Path,
    source: str,
    guard_on: bool = True,
    extra_env: dict[str, str] | None = None,
    files: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run ``source`` as a test file in a child pytest, with the guard loaded as a plugin or not."""
    (tmp_path / "test_planted.py").write_text(source, encoding="utf-8")
    for name, text in (files or {}).items():
        (tmp_path / name).write_text(text, encoding="utf-8")  # in the child's cwd, a pytest tmp dir
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), *sys.path]), **(extra_env or {})}
    plugin = ["-p", "tests.unit.conftest"] if guard_on else []
    argv = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *plugin, "-o", "addopts="]
    return subprocess.run(  # noqa: S603
        [*argv, "-q", "--rootdir", str(tmp_path), str(tmp_path)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )


def test_cf9786_a_planted_offender_fails_even_when_the_error_is_swallowed(tmp_path: Path) -> None:
    done = _run_child(tmp_path, PLANTED)
    assert done.returncode == 1, done.stdout[-800:]
    assert "tests/unit must be hermetic (CF-97-86)" in done.stdout
    assert "database port (127.0.0.1:5432)" in done.stdout
    assert re.search(r"database port \(127\.0\.0\.1:5432\) at test_planted\.py:\d+", done.stdout)
    assert "1 passed" in done.stdout and "1 error" in done.stdout


def test_cf9797_a_violation_names_the_offending_line_not_the_guard() -> None:
    lineno = sys._getframe().f_lineno + 2
    with socket.socket() as sock, pytest.raises(guard.HermeticityViolation) as raised:
        sock.connect(("203.0.113.7", 443))
    message = _consume()[0]
    assert message.endswith(f" at tests/unit/test_cf9786_hermetic_pins.py:{lineno}")
    assert str(raised.value) == message and "conftest" not in message


ENV_NAMES = (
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
ENV_CHILD = f"""
import os

NAMES = {ENV_NAMES!r}

def test_planted_variables_are_gone():
    assert [name for name in NAMES if name in os.environ] == []

def test_a_test_may_set_its_own_afterwards(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql+asyncpg://test@localhost/test")
    assert os.environ["DATABASE_URL"].endswith("/test")
"""


def test_cf9797_every_database_variable_is_removed_from_each_unit_test(tmp_path: Path) -> None:
    planted = dict.fromkeys(ENV_NAMES, "planted-by-the-pin")
    control = _run_child(tmp_path, ENV_CHILD, guard_on=False, extra_env=planted)
    assert control.returncode == 1 and "1 failed, 1 passed" in control.stdout  # the plant is real
    done = _run_child(tmp_path, ENV_CHILD, extra_env=planted)
    assert done.returncode == 0 and "2 passed" in done.stdout, done.stdout[-800:]


def test_cf9797_the_stripped_list_is_the_expected_literal() -> None:
    assert guard.STRIPPED_ENV == ENV_NAMES


# ---------------------------------------------------------------------------
# CF-97-99
# ---------------------------------------------------------------------------
SETTINGS_CHILD = """
from api.config import get_settings


def test_settings_ignore_planted_postgres_variables_and_env_files():
    settings = get_settings()
    assert settings.postgres_port == 5432 and settings.postgres_host == "localhost"
    assert ":5432/" in settings.database_url.get_secret_value()
"""
PLANTED_ENV_FILE = "POSTGRES_PORT=55432\nPOSTGRES_HOST=planted-env-file-host\n"


@pytest.mark.parametrize(
    ("extra_env", "files"),
    [
        ({"POSTGRES_PORT": "55432", "POSTGRES_HOST": "planted-host"}, None),
        ({}, {".env": PLANTED_ENV_FILE}),
        ({}, {".env.local": PLANTED_ENV_FILE}),
    ],
    ids=["environment", "dot-env", "dot-env-local"],
)
def test_cf9799_planted_postgres_settings_never_reach_settings(
    tmp_path: Path, extra_env: dict[str, str], files: dict[str, str] | None
) -> None:
    control = _run_child(tmp_path, SETTINGS_CHILD, guard_on=False, extra_env=extra_env, files=files)
    assert control.returncode == 1, "the plant must reach Settings without the guard"
    done = _run_child(tmp_path, SETTINGS_CHILD, extra_env=extra_env, files=files)
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout[-800:]


IMPORT_TIME_CHILD = (
    "from api.config import get_settings\n\nCACHED_AT_IMPORT = get_settings()\n" + SETTINGS_CHILD
)


def test_cf9799_a_settings_cache_filled_at_import_time_does_not_reach_a_test(
    tmp_path: Path,
) -> None:
    planted = {"POSTGRES_PORT": "55432"}  # read when the module is imported, before any fixture
    control = _run_child(tmp_path, IMPORT_TIME_CHILD, guard_on=False, extra_env=planted)
    assert control.returncode == 1, "the cached import-time value must reach the test unguarded"
    done = _run_child(tmp_path, IMPORT_TIME_CHILD, extra_env=planted)
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout[-800:]


def test_cf9799_the_settings_cache_is_cleared_for_every_test_first() -> None:
    from api.config import get_settings

    assert get_settings.cache_info().currsize == 0
    get_settings()  # a value cached here must not reach the next test


def test_cf9799_the_settings_cache_is_cleared_for_every_test_second() -> None:
    from api.config import get_settings

    assert get_settings.cache_info().currsize == 0


def test_cf9799_the_engine_guard_refuses_a_non_sqlite_driver_called_directly() -> None:
    from sqlalchemy.engine import base

    assert base.Engine is guard.GuardedEngine
    with pytest.raises(guard.HermeticityViolation):
        base.Engine.__init__(base.Engine.__new__(base.Engine), None, None, "squid://h/x")
    assert "real engine for" in _consume()[0]


def test_cf9799_the_call_site_skips_library_frames() -> None:
    lineno = sys._getframe().f_lineno + 2
    with pytest.raises(guard.HermeticityViolation):
        socket.create_connection(("203.0.113.7", 443), timeout=1)  # socket.py sits in between
    message = _consume()[0]
    assert message.endswith(f" at tests/unit/test_cf9786_hermetic_pins.py:{lineno}")
    assert "socket.py" not in message


def test_cf9799_a_postgres_unix_socket_is_refused_but_other_unix_paths_are_not(
    tmp_path: Path,
) -> None:
    pg = tmp_path / ".s.PGSQL.5432"
    for address in (str(pg), os.fsencode(pg)):
        for method in ("connect", "connect_ex"):
            with socket.socket(socket.AF_UNIX) as sock, pytest.raises(guard.HermeticityViolation):
                getattr(sock, method)(address)
    assert len(_consume()) == 4
    with socket.socket(socket.AF_UNIX) as sock, pytest.raises(OSError) as err:
        sock.connect(str(tmp_path / "plain.sock"))  # the OS answers: no such file
    assert not isinstance(err.value, guard.HermeticityViolation) and _consume() == []


def test_cf9799_the_allow_list_key_is_the_path_below_tests_unit() -> None:
    inside = guard.UNIT_DIR / "sub" / "test_cf2401_poller.py"
    assert guard._file_key(inside) == "sub/test_cf2401_poller.py"  # not the bare file name
    assert guard._file_key(guard.UNIT_DIR / "test_cf2401_poller.py") in guard.ALLOW_LOOPBACK
    assert (
        guard._file_key(Path("/elsewhere/test_cf2401_poller.py"))
        == "/elsewhere/test_cf2401_poller.py"
    )
    assert guard.STATE.file == "test_cf9786_hermetic_pins.py"


GUARD_NAMES = {"STATE", "ALLOW_LOOPBACK", "ALLOW_ENGINE", "engine_allowed"}


def _uses_guard_state(source: str) -> list[int]:
    return [
        node.lineno
        for node in ast.walk(ast.parse(source))
        if (isinstance(node, ast.Name) and node.id in GUARD_NAMES)
        or (isinstance(node, ast.Attribute) and node.attr in GUARD_NAMES)
        or (isinstance(node, ast.alias) and node.name in GUARD_NAMES)
    ]


def test_cf9799_no_other_unit_test_can_widen_the_allow_lists() -> None:
    assert _uses_guard_state(
        "from tests.unit import conftest as g\ng.ALLOW_LOOPBACK['x'] = 'y'"
    ) == [2]
    assert _uses_guard_state("from tests.unit.conftest import STATE\nSTATE.file = 'x'") == [1, 2]
    assert _uses_guard_state("x = 1\nSTATES = 2") == []
    offenders = [
        f"{path.name}:{line}"
        for path in sorted(guard.UNIT_DIR.rglob("test_*.py"))
        if path.name != Path(__file__).name
        for line in _uses_guard_state(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


BASE_CONFIG_CHILD = """
from common.config import BaseAppConfig


def test_base_config_ignores_planted_env_files():
    assert BaseAppConfig().log_level == "INFO"
"""


@pytest.mark.parametrize("name", [".env", ".env.local"])
def test_cf9799_the_second_settings_base_never_reads_an_env_file_either(
    tmp_path: Path, name: str
) -> None:
    files = {name: "LOG_LEVEL=planted\n"}  # BaseAppConfig (packages/common), not api Settings
    control = _run_child(tmp_path, BASE_CONFIG_CHILD, guard_on=False, files=files)
    assert control.returncode == 1, "the planted file must reach BaseAppConfig without the guard"
    done = _run_child(tmp_path, BASE_CONFIG_CHILD, files=files)
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout[-800:]


def test_cf9799_a_symlink_to_a_postgres_unix_socket_is_refused(tmp_path: Path) -> None:
    link = tmp_path / "innocent.sock"
    link.symlink_to(tmp_path / ".s.PGSQL.5432")  # dangling is enough: no real socket needed
    for address in (str(link), os.fsencode(link)):
        for method in ("connect", "connect_ex"):
            with socket.socket(socket.AF_UNIX) as sock, pytest.raises(guard.HermeticityViolation):
                getattr(sock, method)(address)
    assert len(_consume()) == 4


@pytest.mark.parametrize("name", ["gethostbyname", "gethostbyname_ex"])
def test_cf9799_the_other_host_lookups_are_refused_for_names_only(name: str) -> None:
    lookup = getattr(socket, name)
    with pytest.raises(guard.HermeticityViolation):
        lookup("api.example.invalid")
    assert "api.example.invalid" in _consume()[0]
    assert lookup("localhost") and lookup("127.0.0.1") and _consume() == []


# ---------------------------------------------------------------------------
# CF-97-107
# ---------------------------------------------------------------------------
CLEAR_HOOK = """
import pytest
from api.config import get_settings


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item):
    yield
    assert not get_settings.cache_info().currsize, "stale Settings left after the test"
"""


def test_cf97107_the_settings_cache_is_cleared_when_each_test_ends(tmp_path: Path) -> None:
    fill = "def test_fill():\n    from api.config import get_settings\n\n    get_settings()\n"
    done = _run_child(tmp_path, fill, files={"conftest.py": CLEAR_HOOK})
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout[-800:]


def test_cf97107_an_abstract_postgres_name_is_refused_and_a_plain_abstract_name_passes() -> None:
    with socket.socket(socket.AF_UNIX) as sock, pytest.raises(guard.HermeticityViolation):
        sock.connect("\0/run/postgresql/.s.PGSQL.5432")  # the raw check runs before realpath
    assert len(_consume()) == 1
    with socket.socket(socket.AF_UNIX) as sock, pytest.raises(OSError) as err:
        sock.connect("\0plain-name")  # realpath may raise ValueError: the guard lets this through
    assert not isinstance(err.value, guard.HermeticityViolation) and _consume() == []


def test_cf97107_a_bytes_host_name_is_refused_and_recorded() -> None:
    with pytest.raises(guard.HermeticityViolation):
        socket.getaddrinfo(b"api.example.invalid", 443)
    assert "api.example.invalid" in _consume()[0]
    assert socket.getaddrinfo(b"localhost", 80) and socket.getaddrinfo(b"127.0.0.1", 80)
    assert _consume() == []


LATE_CHILD = """
from pydantic_settings import BaseSettings, SettingsConfigDict


class Plain(BaseSettings):
    log_level: str = "INFO"


def test_a_late_class_and_an_explicit_env_file_never_read_dot_env():
    class Late(Plain):
        model_config = SettingsConfigDict(env_file=".env")

    assert Late().log_level == "INFO"
    assert Plain(_env_file=".env").log_level == "INFO"
"""


def test_cf97107_a_late_class_and_an_explicit_env_file_never_read_dot_env(tmp_path: Path) -> None:
    files = {".env": "LOG_LEVEL=planted\n"}  # only ever under the child's tmp_path cwd
    control = _run_child(tmp_path, LATE_CHILD, guard_on=False, files=files)
    assert control.returncode == 1, "the planted file must be read without the guard"
    done = _run_child(tmp_path, LATE_CHILD, files=files)
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout[-800:]


KEY_CHILD = """
from pathlib import Path

from tests.unit import conftest as guard


def test_a_file_outside_tests_unit_is_keyed_by_its_full_path():
    assert Path(guard.STATE.file) == Path(__file__)
"""


def test_cf97107_the_fixture_keys_the_allow_lists_with_file_key(tmp_path: Path) -> None:
    done = _run_child(tmp_path, KEY_CHILD)
    assert done.returncode == 0 and "1 passed" in done.stdout, done.stdout[-800:]
