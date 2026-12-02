"""CF-97-66 (dash and flag names) and CF-97-67 (descriptor-based reads) of the secret-literal scan.

Every credential-shaped value is built at run time. Failures of the file system are monkeypatched,
because the suite may run as root.
"""

from __future__ import annotations

import os
import re
import stat
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.unit.test_cf9749_scan_files import run, write
from tests.unit.test_fihyg01_secret_literals import assert_no_leak, deadline, hits_for, rand, scan

# ---------------------------------------------------------------------------
# CF-97-66: a name may carry a "-" or "--" prefix that starts the token
# ---------------------------------------------------------------------------
POSITIVE = [  # (file, line template, word)
    ("plain.txt", '-API_KEY = "{v}"', "KEY"),
    ("plain.txt", '--API_KEY = "{v}"', "KEY"),
    ("run.sh", '--api-key="{v}"', "KEY"),
    ("run.sh", "--api-key='{v}'", "KEY"),
    ("run.sh", "--password={v}", "PASSWORD"),
    ("run.sh", "--api-key {v}", "KEY"),
    ("run.md", "--password={v}", "PASSWORD"),
    ("run.md", "  --token={v}", "TOKEN"),
    ("run.yml", "- --client-secret={v}", "SECRET"),
    ("run.py", 'cmd = ["tool", "--api-key", "{v}"]', None),
    ("run.py", 'run("--password" "{v}")', None),
    ("run.py", 'x = f(--password "{v}")', "PASSWORD"),
    ("run.sh", 'curl --bearer "{v}" https://example.invalid', "BEARER"),
    ("run.sh", '(--secret "{v}")', "SECRET"),
    ("run.sh", 'foo,--passwd="{v}"', "PASSWD"),
    ("run.sh", "docker run -e -DB_PASSWORD={v}", "PASSWORD"),
]


@pytest.mark.parametrize(("name", "template", "word"), POSITIVE)
def test_cf9766_dash_and_flag_forms_are_found(name: str, template: str, word: str | None) -> None:
    got = hits_for(name, template.format(v=rand()))
    if word is None:  # a quoted flag name followed by a separate quoted value: not a flag form
        assert got == []
    else:
        assert [h[1:] for h in got] in ([(word, "entropy")], [(word, "unquoted")])


@pytest.mark.parametrize(
    "line",
    [
        "--password=${PASSWORD}",
        "--password=$DB_PASSWORD_FROM_THE_ENV_X",
        '--api-key="<your-api-key-goes-here>"',
        "--token-file=/etc/ssl/{v}",
        "--password=changeme-admin-test-pass",
        '--api-key "$API_KEY_VALUE_FROM_ENV_X"',
        "--key=",
        "--password",
        "--monkeypatch={v}",
        "--passwords-file {v}.txt",
        "--help {v}",
        "-- {v}",
        "(API|Admin)-Key:|{v}",
    ],
)
def test_cf9766_flag_negatives(line: str) -> None:
    for name in ("run.sh", "run.md", "run.py"):
        assert hits_for(name, line.replace("{v}", rand())) == [], (name, line)


def test_cf9766_a_grep_pattern_with_dashed_headers_is_not_a_flag() -> None:
    line = (
        "grep -rIli -E 'BEGIN (EC )?PRIVATE "
        + "KEY|X-(API|Admin)-"
        + "Key:|X-Live-Confirm-Token:' x"
    )
    assert hits_for("run.md", line) == [] and hits_for("run.sh", line) == []


def test_cf9766_a_dash_inside_a_token_stays_part_of_the_name() -> None:
    v = rand()
    # a dash inside a token belongs to the name (as before): the whole dashed name is judged
    assert [h[1:] for h in hits_for("run.sh", f"x--password={v}")] == [("PASSWORD", "unquoted")]
    got = hits_for("run.sh", f'my-api-key="{v}"')
    assert [h[1:] for h in got] == [("KEY", "entropy")]
    assert hits_for("run.sh", f"x--monkeypatch={v}") == []


def test_cf9766_yaml_list_items_and_markdown_bullets_are_unchanged() -> None:
    v = rand()
    assert [h[1:] for h in hits_for("c.yml", f"- api_key: {v}")] == [("KEY", "unquoted")]
    assert hits_for("c.yml", "- name: some-service-name-that-is-long-enough-x") == []
    assert hits_for("README.md", "- KEY: the key that the service sends in the header") == []


def test_cf9766_the_same_lines_are_found_in_both_modes(tmp_path: Path) -> None:
    v = rand()
    lines = [f'--api-key="{v}"', f"--password={v}", f'-API_KEY = "{v}"']
    write(tmp_path, "run.sh", "\n".join(lines) + "\n")
    done = run(tmp_path, "--files", "run.sh")
    assert sorted(done.stdout.splitlines()) == [
        "run.sh:1: KEY [entropy]",
        "run.sh:2: PASSWORD [unquoted]",
        "run.sh:3: KEY [entropy]",
    ]
    assert_no_leak(v, done.stdout + done.stderr)


def test_cf9766_the_output_never_holds_the_value_or_the_flag_text(tmp_path: Path) -> None:
    v, w = rand(30), rand(30)
    write(tmp_path, "run.sh", f'--{w}-api-key="{v}"\n--password={v}\n--token {w}\n')
    done = run(tmp_path, "--files", "run.sh")
    assert done.returncode == 1
    for value in (v, w):
        assert_no_leak(value, done.stdout + done.stderr)
    assert all(
        re.fullmatch(r"\S+:\d+: [A-Z]+ \[[a-z-]+\]", row) for row in done.stdout.splitlines()
    )


@pytest.mark.parametrize(
    "line",
    [
        "--" * 200000 + 'API_KEY="x"',
        "- " * 200000,
        "--password " * 100000,
        "--a" * 300000,
        "-" * 2_000_000,
    ],
)
def test_cf9766_pathological_dash_lines_finish_quickly(line: str) -> None:
    start = time.perf_counter()
    with deadline(5.0):
        scan.scan_line("run.sh", 1, line, True, True, False, False)
    assert time.perf_counter() - start < 5.0


def test_cf9766_the_docstring_lists_the_flag_forms_and_drops_the_old_gap() -> None:
    flat = " ".join(scan.__doc__.split())
    for phrase in ("CF-97-66", "--api-key", "--password", "O_NOFOLLOW"):
        assert phrase in flat
    assert "command-line flag forms" not in flat


# ---------------------------------------------------------------------------
# CF-97-67: one descriptor, O_NOFOLLOW, fstat checks, a capped read
# ---------------------------------------------------------------------------
needs_nofollow = pytest.mark.skipif(not hasattr(os, "O_NOFOLLOW"), reason="no O_NOFOLLOW")


@needs_nofollow
def test_cf9767_a_link_swapped_in_after_the_walk_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = write(tmp_path / "elsewhere", "t.py", f'API_KEY = "{rand()}"\n')
    swapped = tmp_path / "swapped.py"
    swapped.symlink_to(target)
    monkeypatch.setattr(scan, "_walk", lambda _root, _result: iter([str(swapped)]))
    result = scan.scan_files([str(tmp_path)])
    assert result.hits == [] and result.unreadable == [scan.quote_path(str(swapped))]


def test_cf9767_the_checks_run_on_the_descriptor_not_on_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "a.py", f'API_KEY = "{rand()}"\n')
    real = os.stat

    def stat_must_not_see_the_file(path: object, *a: object, **k: object) -> object:
        if Path(str(path)).name == "a.py":
            raise AssertionError("the file was stat'ed by path")
        return real(path, *a, **k)  # type: ignore[call-overload]

    monkeypatch.setattr(os, "stat", stat_must_not_see_the_file)
    assert [h.word for h in scan.scan_files([str(tmp_path)]).hits] == ["KEY"]


def test_cf9767_a_file_that_reports_size_zero_is_still_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "proc_like.txt", "x" * 1000)
    real = os.fstat
    monkeypatch.setattr(scan, "MAX_FILE_BYTES", 100)
    monkeypatch.setattr(
        os, "fstat", lambda fd: SimpleNamespace(st_mode=real(fd).st_mode, st_size=0)
    )
    result = scan.scan_files([str(tmp_path)])
    assert result.unreadable == [scan.quote_path(str(tmp_path / "proc_like.txt"))]
    assert result.lines == 0


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="no /proc")
def test_cf9767_a_proc_file_with_size_zero_is_read() -> None:
    result = scan.scan_files(["/proc/self/status"])
    assert result.lines > 0 and result.unreadable == []


def test_cf9767_a_non_regular_descriptor_is_refused_and_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "a.py", "x = 1\n")
    opened: list[int] = []
    closed: list[int] = []
    real_open, real_close = os.open, os.close

    def spy_open(path: object, *a: object, **k: object) -> int:
        fd: int = real_open(path, *a, **k)  # type: ignore[call-overload]
        opened.append(fd)
        return fd

    def spy_close(fd: int) -> None:
        closed.append(fd)
        real_close(fd)

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(os, "close", spy_close)
    monkeypatch.setattr(os, "fstat", lambda _fd: SimpleNamespace(st_mode=stat.S_IFDIR, st_size=0))
    result = scan.scan_files([str(tmp_path)])
    assert len(result.unreadable) == 1 and opened and set(opened) <= set(closed)


def test_cf9767_a_fifo_is_refused_without_blocking(tmp_path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("no fifo")
    os.mkfifo(tmp_path / "pipe")
    with deadline(5.0):
        result = scan.scan_files([str(tmp_path)])
    assert result.unreadable == [scan.quote_path(str(tmp_path / "pipe"))]


def test_cf9767_the_flags_are_nofollow_and_nonblocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "a.py", "x = 1\n")
    seen: list[int] = []
    real = os.open

    def spy(path: object, flags: int, *a: object, **k: object) -> int:
        seen.append(flags)
        return real(path, flags, *a, **k)  # type: ignore[no-any-return]

    monkeypatch.setattr(os, "open", spy)
    scan.scan_files([str(tmp_path / "a.py")])
    assert seen and all(flags & getattr(os, "O_NOFOLLOW", 0) for flags in seen)
    assert all(flags & getattr(os, "O_NONBLOCK", 0) for flags in seen)


def test_cf9767_the_unlistable_directory_message_says_cannot_be_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, "locked/x.py", "x = 1\n")
    real = os.scandir

    def deny(path: object = ".") -> object:
        if Path(str(path)).name == "locked":
            raise PermissionError(13, "denied", str(path))
        return real(path)  # type: ignore[call-overload]

    monkeypatch.setattr(os, "scandir", deny)
    code = scan.main(["--files", str(tmp_path)])
    err = capsys.readouterr().err
    assert code == 2 and f"{tmp_path / 'locked'}: cannot be listed" in err
    assert "unreadable or too large" not in err and "1 unreadable" in err


def test_cf9767_an_oversized_file_is_refused_before_any_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write(tmp_path, "big.txt", "x\n")
    real = os.fstat
    monkeypatch.setattr(scan, "MAX_FILE_BYTES", 10)
    monkeypatch.setattr(
        os, "fstat", lambda fd: SimpleNamespace(st_mode=real(fd).st_mode, st_size=11)
    )

    def no_read(_fd: int, _n: int) -> bytes:
        raise AssertionError("an oversized file was read")

    monkeypatch.setattr(os, "read", no_read)
    result = scan.scan_files([str(tmp_path)])
    assert result.unreadable == [scan.quote_path(str(tmp_path / "big.txt"))]


# ---------------------------------------------------------------------------
# the accepted gaps named in the docstring are real (SE-9766-02, CR-HYG-23), CR-HYG-22
# ---------------------------------------------------------------------------
STILL_MISSED = [  # (file, line template)
    ("run.sh", "docker run tool -p{v}"),
    ("run.sh", 'tool -p "{v}"'),
    ("run.py", 'cmd = ["tool", "--password", "{v}"]'),
    ("run.yml", "args:\n  - --password\n  - {v}"),
    ("run.yml", "args: --password={v}"),
    ("run.sh", "PGPASSWORD={v} psql"),
    ("README.md", 'API_KEY = "{v}"'),
    ("run.py", 'cmd = "API_KEY = \\"{v}\\""'),
    ("run.py", 'x = "--password=\\"{v}\\""'),
    ("run.sh", '--password"{v}"'),
]


@pytest.mark.parametrize(("name", "template"), STILL_MISSED)
def test_cf9766_the_documented_gaps_are_still_gaps(name: str, template: str) -> None:
    v = rand()
    for line in template.replace("{v}", v).split("\n"):
        assert hits_for(name, line) == [], (name, template)


def test_cf9766_the_docstring_names_each_of_those_gaps() -> None:
    flat = " ".join(scan.__doc__.split())
    for phrase in (
        "-p<value>",
        '["--password", "<value>"]',
        "``args:`` lists",
        "``args: --password=<value>``",
        "``PGPASSWORD=<value>``",
        "quoted values in ``.md`` files",
        "a value in escaped quotes inside a string",
    ):
        assert phrase in flat
