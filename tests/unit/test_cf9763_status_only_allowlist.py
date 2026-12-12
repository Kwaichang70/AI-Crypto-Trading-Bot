"""
tests/unit/test_cf9763_status_only_allowlist.py
-----------------------------------------------
CF-97-63: the shared status-only command check (``_status_only_command_support``) is an allowlist.
Every option that is not in its table fails, including the key-printing forms (`--libcurl -`,
`--trace*`, `-v`, `-D -`, `-i`, `-K`, `--next`, `-c -`, `-o /dev/stdout`, `-H @/dev/stdin`,
`-w @`), abbreviations and options a later curl adds. Real runbook commands are planted too.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.unit._status_only_command_support import call_problems, command_problems

_ROOT = Path(__file__).resolve().parents[2]
_PAGE = (_ROOT / "docs" / "runbooks" / "dashboard-cannot-stop-a-run.md").read_text("utf-8")
_CADDY = (_ROOT / "docs" / "runbooks" / "caddy-metrics-block.md").read_text("utf-8")
_BASE = "curl -s {} -o /dev/null -w '%{{http_code}}\\n' https://h/"
_OUT = ('-o "$OUT"',)

_CURL_FORBIDDEN = [
    "--libcurl -", "--libcurl out.c", "--trace -", "--trace-ascii -", "--trace-time", "-v",
    "--verbose", "-sv", "-i", "--include", "-D -", "--dump-header -", "-I", "-K -", "--config c",
    "--next", "-c -", "--cookie-jar -", "-b x", "-o /dev/stdout", "-o/dev/stdout", "-o -",
    "--output -", "-k", "--insecure", "-H @/dev/stdin", "-H @-", "-H @hdrs", "-w @-",
    "--write-out @f", "-w '%{header_json}'", "-w '%header{set-cookie}'", "-w '%{json}'",
    "--stderr -", "-u u:p", "-x http://p/", "-L", "-d @-", "--data @f", "--json @f", "--verb",
    "--max 5", "--silen", "--path-as-i", "-T f", "-F a=@f", "-O", "-J", "-:", "--url https://x/",
    "--max-time x", "-m 5x", "-X 'GET --foo'", "-X 'a b' -X $(id)",
    "https://second.invalid/", "-H \"$(cat k)\"", "-q", "-sq", "-H @<(hdrs api)",
    "-H @<(cat /etc/hosts)", "-H @<(hdrs api; cat x)", "-H @<(hdrs other)", "-H @PROCSUB",
]  # fmt: skip
_WGET_FORBIDDEN = [
    "-d", "--debug", "-S", "-qS", "--server-response", "-O -", "-qO -", "--output-document=-",
    "--output-document -", "-o -", "--output-file=-", "--post-file=f", "--header=A:b", "-q -v",
    "http://second.invalid/",
]  # fmt: skip
_ALLOWED = [
    "curl -s -o /dev/null -w '%{http_code}\\n' https://h/",
    "curl -fsS -m 5 --max-time 5 -o /dev/null -w '%{http_code} %{size_download}\\n' https://h/",
    "curl --silent --show-error --fail --path-as-is -o /dev/null --write-out '%{http_code}' u",
    "curl -s -X POST -H 'A: b' -d '{}' -o /dev/null -w '%{http_code}\\n' https://h/",
    "    printf x; curl -s -o /dev/null -w '%{http_code}\\n' \"https://h$p\"; echo done",
    "`curl -s -o /dev/null -w '%{http_code}\\n' https://h/`",
    "Run `curl -s -o /dev/null -w '%{http_code}\\n' https://h/` and read the code.",
    "$DC exec -T caddy wget -q -O /dev/null 'http://ui/'; echo \"rc=$?\"",
    "wget --quiet --output-document=/dev/null http://ui/",
    "wget -qO /dev/null http://ui/",
    "curl -s -o /dev/null -w '%{http_code}\\n' https://h/ | cat",
    "CURL -s -o /dev/null -w '%{http_code}\\n' https://h/",
    "curl --silent --output /dev/null --write-out '%{http_code}' https://h/",
    "curl -q -s -o /dev/null -w '%{http_code}\\n' -H @<(hdrs api) https://h/",
    "curl -q -o /dev/null -w '%{http_code}\\n' -H @<(hdrs api admin live) https://h/",
]  # fmt: skip


@pytest.mark.parametrize("option", _CURL_FORBIDDEN)
def test_a_curl_option_outside_the_allowlist_is_found(option: str) -> None:
    line = _BASE.format(option)
    if option.startswith("https"):
        line = _BASE.format("") + " " + option
    assert command_problems(line) != []


@pytest.mark.parametrize("option", _WGET_FORBIDDEN)
def test_a_wget_option_outside_the_allowlist_is_found(option: str) -> None:
    assert command_problems(f"$DC exec -T caddy wget -q -O /dev/null {option} 'http://ui/'") != []


@pytest.mark.parametrize("line", _ALLOWED)
def test_an_allowed_command_passes(line: str) -> None:
    assert command_problems(line) == []


@pytest.mark.parametrize(
    "line",
    [
        "curl -s -o /dev/null -w '%{http_code}\\n' https://h/ 2>&1",
        "curl -s -o /dev/null -w '%{http_code}\\n' https://h/ > out",
        "curl -s -o /dev/null -w '%{http_code}\\n' 'https://h/",
        "curl -s -w '%{http_code}\\n' https://h/",
        "curl -s -o /dev/null https://h/",
        "curl -s -o /dev/null -o /dev/null -w '%{http_code}\\n' https://h/",
        "curl -s -o /dev/null -w '%{http_code}\\n' -w '%{http_code}\\n' https://h/",
        "curl -s -o /dev/null -w '%{http_code}\\n'",
        "curl -s -o /dev/null -w '%{http_code}\\n' https://h/ --",
        "curl -s -o -o /dev/null -w '%{http_code}\\n' https://h/",
        "curl -s -o /dev/null -w '%{http_code}\\n' https://h/ --libcurl",
        "curl -s -o /dev/null -w '%{http_code}\\n' https://h/ -H 'a`b' -v",  # quoted backtick
        "curl -q -s -o /dev/null -w '%{http_code}\\n' -H @<(cat /etc/hosts) https://h/",
        "curl -q -s -o /dev/null -w '%{http_code}\\n' -H @<(hdrs other) https://h/",
        "curl -q -s -o /dev/null -w '%{http_code}\\n' -H @PROCSUB https://h/",
        "curl -s -o /dev/null -w '%{http_code}\\n' https://h/ >",
        "curl -s -o /dev/null -w '%{http_code}\\n' https://h/ 'x",
        "curl -s -o /dev/null -w 'x' https://h/",
        "curl -s -X 'a b' -o /dev/null -w '%{http_code}\\n' https://h/",
    ],
)
def test_a_malformed_or_incomplete_command_is_found(line: str) -> None:
    assert command_problems(line) != []


def test_an_option_cannot_hide_behind_a_first_allowed_output() -> None:
    line = "curl -s -o - -o /dev/null -w '%{http_code}\\n' https://h/"
    assert command_problems(line) != []


def test_the_output_values_follow_the_parameter() -> None:
    line = "curl -s -o \"$OUT\" -w '%{http_code}\\n' https://h/"
    assert command_problems(line, curl_outputs=_OUT) == []
    assert command_problems(line) != []
    assert command_problems("curl -s -o '$OUT' -w '%{http_code}\\n' u", curl_outputs=_OUT) == []


def _plant(text: str, needle: str, option: str) -> str:
    assert needle in text
    return text.replace(needle, f"{needle} {option}", 1)


@pytest.mark.parametrize("option", _CURL_FORBIDDEN[:40])
def test_each_option_planted_in_a_real_runbook_command_is_found(option: str) -> None:
    assert command_problems(_plant(_CADDY, "curl -s --path-as-is", option)) != []
    page = _plant(_PAGE, "curl -q -s --max-time 90", option)
    assert command_problems(page, curl_outputs=_OUT) != []


@pytest.mark.parametrize("option", ["--libcurl -", "--trace -", "-v", "-i", "-D -", "-K -"])
def test_extra_arguments_of_a_call_line_get_the_same_allowlist(option: str) -> None:
    assert call_problems(_PAGE) == []
    assert call_problems(f"call_api GET /x {option}") != []
    assert call_problems("call_api GET /x -H 'A: b' -d '{}'") == []
    assert call_problems(_plant(_PAGE, "call_api GET /emergency/kill-switch", option)) != []


@pytest.mark.parametrize(
    "line",
    [
        "curl https://h/",
        'curl "$URL"',
        "curl $URL",
        "curl 'https://h/'",
        "$DC exec -T caddy wget http://ui/",
        'WGET "$URL"',
        "  curl\thttps://h/",
    ],
)
def test_a_command_without_options_is_found(line: str) -> None:
    assert command_problems(line) != []


@pytest.mark.parametrize(
    "prose",
    [
        "`--path-as-is` keeps curl from tidying the path.",
        "Use curl or wget to ask the host.",
        "The curl command prints the code; wget is not installed.",
        "curl 7.55.0 or later; use curl 8 or wget 1.21.",
    ],
)
def test_prose_about_the_tools_is_not_a_command(prose: str) -> None:
    assert command_problems(prose) == []


_NL = "\\\n  "  # a backslash, a newline and the indent of the next line
_FOUND = [
    "curl localhost:8000/x -v", "curl api:8000/x", "curl 127.0.0.1:8000/x", "curl host/x",
    "curl api:8000", "curl \\", f"curl {_NL}api:8000/x", "$DC exec -T caddy wget ui:3000/x",
    f"curl {_NL}-v -o /dev/null -w '%{{http_code}}' https://h/",
    f"curl -s {_NL}-o /dev/null {_NL}-w '%{{http_code}}\\n' {_NL}--libcurl - https://h/",
    f"curl -s -o /dev/null {_NL}-w '%{{http_code}}\\n' https://h/ {_NL}-i",
    f"$DC exec -T caddy wget -q -O /dev/null {_NL}-d 'http://ui/'",
    "curl op@localhost:8000/x", "curl [::1]:8000/x", "curl ftp://h/", "curl file:///x",
    "curl {h,i}/x", "curl op@host/x",
]  # fmt: skip


@pytest.mark.parametrize("line", _FOUND)
def test_a_scheme_less_or_continued_command_is_checked_as_one_command(line: str) -> None:
    assert command_problems(line) != []


def test_a_continued_allowed_command_or_call_line_passes_and_an_offender_fails() -> None:
    line = f"curl -s -o /dev/null {_NL}-w '%{{http_code}}\\n' {_NL}https://h/"
    assert command_problems(line) == []
    assert command_problems(line.replace("\n", "\r\n")) == []  # CRLF files
    assert call_problems(f"call_api GET /x {_NL}-H 'A: b'") == []
    assert call_problems(f"call_api GET /x {_NL}-H 'A: b' {_NL}--libcurl -") != []


@pytest.mark.parametrize(
    "extra",
    ["-o out", "-w x", "-w '%{http_code}'", "-o /dev/null", "https://evil.invalid/", "> out",
     "2>&1", '-H "X-API-Key: $API_KEY"', '-d "$ADMIN_KEY"', "-H @<(cat /etc/hosts)",
     "-H @<(hdrs api)"],
)  # fmt: skip
def test_a_call_line_cannot_carry_a_url_an_output_a_key_or_a_foreign_header_file(
    extra: str,
) -> None:
    assert call_problems(f"call_api GET /x {extra}") != []
