"""
tests/unit/test_cf9737_r4_runbooks.py
--------------------------------------
CF-97-37 patch 37-D(b) (release R4, runbooks): pins for the operator fallback page, Part 2 of the
auth runbook and the release table. Text pins (tables of needles and ``old ==> new`` planted
offenders) plus behaviour tests that run the real helper block and the real G3 block with fake
programs. No docker, no caddy. Keys are generated per run.
"""

from __future__ import annotations

import math
import os
import re
import secrets
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.unit._status_only_command_support import call_problems, command_problems

_ROOT = Path(__file__).resolve().parents[2]
_PAGE = _ROOT / "docs" / "runbooks" / "dashboard-cannot-stop-a-run.md"
_SWITCH = _ROOT / "docs" / "runbooks" / "api-key-auth-switch.md"
_DEPLOY = _ROOT / "docs" / "runbooks" / "deploy-fase1-minimumset.md"
_PART2 = "# API key auth switch (CF-97-37): Part 2"
needs_bash = pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _fences(text: str) -> list[str]:
    return re.findall(r"```bash\n(.*?)\n```", text, re.S)


def _lines(table: str) -> list[str]:
    """One needle per line (``<NL>`` is a newline)."""
    return [r.replace("<NL>", "\n") for r in table.strip("\n").splitlines()]


def _pairs(table: str) -> list[tuple[str, str]]:
    """Planted offenders: one ``old ==> new`` per line (``<EMPTY>`` is nothing)."""
    rows = (r.split(" ==> ") for r in _lines(table))
    return [(old, "" if new == "<EMPTY>" else new) for old, new in rows]


def _missing(needles: str, *texts: str) -> list[str]:
    return [n for n in _lines(needles) if not any(n in t for t in texts)]


def _bash(*args: str, env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess[str]:
    exe = shutil.which("bash") or "bash"
    return subprocess.run(  # noqa: S603 - fixed argv, test-owned script text
        [exe, *args], env=env, cwd=cwd, capture_output=True, text=True, check=False
    )


@needs_bash
@pytest.mark.parametrize("which", ["page", "part2"])
def test_every_bash_block_parses(which: str, tmp_path: Path) -> None:
    text = _read(_PAGE) if which == "page" else _read(_SWITCH).split(_PART2)[1]
    for i, block in enumerate(_fences(text)):
        script = tmp_path / f"b{i}.sh"
        script.write_text(
            block.replace("<host>", "h.invalid").replace("PASTE-THE-RUN-ID-HERE", "0")
        )
        assert _bash("-n", str(script), env=dict(os.environ), cwd=tmp_path).returncode == 0, i


# ---------------------------------------------------------------------------
# The fallback page
# ---------------------------------------------------------------------------

_HELPER = (
    'call_{n}() {pad}{{ local m=$1 p=$2; shift 2; : >"$OUT"; curl -q -s --max-time 90 '
    '-o "$OUT" -w \'%{{http_code}}\\n\' -X "$m" -H @<(hdrs {h}) "$@" "$API_BASE$p"; }}'
)
_HELPERS = [
    _HELPER.format(n="api", pad="  ", h="api"),
    _HELPER.format(n="admin", pad="", h="admin"),
]
_JQ = set(
    _lines(
        r"""
jq -r '.latched' "$OUT"
jq -r '.wasLatched' "$OUT"
jq -r '.status' "$OUT"
jq -r '.status, (.flatten.outcome // "-"), (.flatten.complete // "-")' "$OUT"
jq -r '.status, (.flatten.outcome // "-"), (.unprotectedPositions | length), .exposureUnknown' "$OUT"
jq -r '.unprotectedPositions[] | "\(.symbol) \(.qty) \(.source)"' "$OUT"
jq -r '.positions[] | "\(.symbol) \(.quantity)"' "$OUT"
jq -r -c '.detail.code? // .detail' "$OUT"
jq -r '.items[] | select(.status=="running" or .status=="resuming" or .status=="orphaned") | "\(.id) \(.status) \(.runMode) \(.config.strategy_name // "-")"' "$OUT"
"""  # noqa: E501
    )
)
_CALLS = {
    ("api", "GET", "/emergency/kill-switch"),
    ("admin", "POST", "/emergency/kill-switch"),
    ("api", "GET", "/runs?include_archived=false&limit=500"),
    ("api", "DELETE", "/runs/$RUN?flatten=true"),
    ("api", "GET", "/runs/$RUN"),
    ("api", "GET", "/runs/$RUN/positions"),
    ("api", "POST", "/runs/$RUN/emergency-stop?flatten=true"),
    ("admin", "POST", "/emergency/kill-switch/clear"),
}
_CALL = re.compile(r"""^call_(api|admin)\s+(GET|POST|DELETE)\s+(['"]?)(/\S*?)\3(?:\s|$)""", re.M)
_KEY_VAR = re.compile(r"\$\{?(?:API_KEY|ADMIN_KEY)\b")
_KEY_OK = (
    re.compile(r"""^(api|admin)\)\s+\[ -n "\$\{(API|ADMIN)_KEY:-\}" \]\s+&&\s+printf 'X-"""),
    re.compile(r"""^history \| grep -c -F -f <\(printf '%s\\n' "\$(API|ADMIN)_KEY"\)$"""),
)
_SEP = r"[`'\"\s]*(?:back\s+)?(?:=|to|as|is|:)?[`'\"\s]*"  # `=`, " to ", " back to `" and the like
_OPEN_ADVICE = re.compile(
    rf"require_api_auth{_SEP}(?:false|0|off|no|n)\b|env_set\s+REQUIRE_API_AUTH"
    rf"|trading_environment{_SEP}(?:dev|test)",
    re.IGNORECASE,
)


def _page_problems(text: str) -> list[str]:
    problems = command_problems(text, curl_outputs=('-o "$OUT"',), forbid_key_literals=True)
    problems += call_problems(text)
    curls = [ln.strip() for ln in text.splitlines() if "curl -" in ln and ln.startswith("call_")]
    if curls != _HELPERS:
        problems.append("the two helper lines must be exactly the reviewed ones")
    if [ln for ln in text.splitlines() if "curl -" in ln and not ln.startswith("call_")]:
        problems.append("a curl outside the two helpers")
    if _OPEN_ADVICE.search(text):
        problems.append("the page must never advise opening the API (R-37D-48)")
    jq = {ln.strip() for ln in text.splitlines() if ln.startswith("jq ")}
    problems += [f"unexpected jq line: {j}" for j in sorted(jq - _JQ)]
    problems += [f"missing jq line: {j}" for j in sorted(_JQ - jq)]
    for ln in text.splitlines():
        if _KEY_VAR.search(ln) and not any(p.match(ln.strip()) for p in _KEY_OK):
            problems.append(f"key expanded outside hdrs: {ln.strip()}")
        if re.match(r"\s*(export\s+(API_KEY|ADMIN_KEY)\b|set\s+-\w*x\b|bash\s+-x\b)", ln):
            problems.append(f"forbidden shell line: {ln.strip()}")
    found = {(w, m, p) for w, m, _q, p in _CALL.findall(text)}
    problems += [f"call set differs: {c}" for c in sorted(found ^ _CALLS)]
    problems += [f"non-canonical path {c[2]}" for c in found if c[2].split("?")[0].endswith("/")]
    for block in _fences(text):
        lines = block.splitlines()
        load = [i for i, ln in enumerate(lines) if re.match(r"(read -rs|API_KEY=\$\(grep)", ln)]
        if load and "unset API_KEY ADMIN_KEY" not in lines[: load[0]]:
            problems.append("keys are loaded without unsetting an exported value first")
    return problems


_PAGE_PLANTED = r"""
-w '%{http_code}\n' -X "$m" -H @<(hdrs api) ==> -w '%{http_code}\n' -w '%{header_json}' -X "$m" -H @<(hdrs api)
--max-time 90 -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs api) ==> --max-time 90 --next -s https://x.invalid/ -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs api)
-X "$m" -H @<(hdrs admin) ==> -X "$m" -H 'x-admin-key: abc' -H @<(hdrs admin)
--max-time 90 -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs admin) ==> --max-time 90 -c - -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs admin)
-X "$m" -H @<(hdrs api) "$@" ==> -k -X "$m" -H @<(hdrs api) "$@"
shift 2; : >"$OUT"; curl -q -s --max-time 90 -o "$OUT" ==> shift 2; curl -q -s -o "$OUT"
curl -q -s --max-time 90 -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs api) ==> curl -s -q --max-time 90 -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs api)
curl -q -s --max-time 90 -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs admin) ==> curl -s --max-time 90 -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs admin)
jq -r '.status' "$OUT" ==> jq -r 'tostring' "$OUT"
jq -r -c '.detail.code? // .detail' "$OUT" ==> jq -r '.detail.code // .detail' "$OUT"
unset API_KEY ADMIN_KEY<NL>read -rs ==> read -rs
unset API_KEY ADMIN_KEY<NL>API_KEY=$(grep ==> export API_KEY<NL>API_KEY=$(grep
call_api GET /emergency/kill-switch<NL> ==> call_api GET /emergency/kill-switch/<NL>
call_api GET "/runs/$RUN/positions" ==> call_api GET "/runs/$RUN/positions/"
call_admin POST /emergency/kill-switch/clear -H ==> call_api POST /emergency/kill-switch/clear -H
history | grep -c -F -f <(printf '%s\n' "$ADMIN_KEY") ==> echo "$ADMIN_KEY"
1. If any call still works, press the kill switch (4.2) first. ==> 1. Set `REQUIRE_API_AUTH=false` and restart.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Put `require_api_auth=False` in .env.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Set `REQUIRE_API_AUTH` to `false`.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Use TRADING_ENVIRONMENT as `development`.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Set REQUIRE_API_AUTH=0 and restart.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Set `REQUIRE_API_AUTH=off`.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Set REQUIRE_API_AUTH=no.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Set `TRADING_ENVIRONMENT=test`.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Set REQUIRE_API_AUTH back to false.
1. If any call still works, press the kill switch (4.2) first. ==> 1. Run `env_set  REQUIRE_API_AUTH`.
"""  # noqa: E501
_PAGE_NEEDLES = r"""
**Read fields only after a `200`.**
Re-run the status read (4.3) until it answers `200`
the Stop Run or emergency-stop button is missing
manage open positions through the exchange
in the dashed form
limit=500
jq -r -c '.detail.code? // .detail' "$OUT"
### 4.6 No key works, or the API does not answer
do not roll the flip back
`$DC stop api`
cf2401-live-context.md
'name=-api-1$'
buys minus sells
can leave the ledger behind the exchange
**Sell at most the smaller of the recorded quantity (step 2) and the fills-derived quantity**
this is why the fills-derived quantity can be smaller than the recorded one.
**Never sell more than that quantity or the free balance, and never use "Max".**
sell at most that quantity, never more than the free balance
| 403 | the admin key is wrong
a 429 cannot happen on 4.2 or 4.5
| 429 on 4.4 | the API key is wrong
a correct key passes at once
| 429 on the stop (`DELETE`, 4.3) | the rate limit, or a wrong key: use 4.4
No live run is `running`, `resuming` or `orphaned`
**skip the kill-switch steps**
5 minutes or less
expected `0` on all three
printenv API_KEY ADMIN_KEY | wc -l
on a **paper** run (never a live one)
A step that does not give the expected result blocks the release.
"""
_STEPS_46 = (
    "1. If any call still works, press the kill switch (4.2) first.",
    "2. If any call still works, read and record the run's positions **before** you stop the api",
    "3. Stop the api process.",
    "4. Go to the exchange's own interface. Find the run's orders by the client-id prefix `<RUN>-`",
)


def test_the_shared_check_catches_a_lowercase_key_literal() -> None:
    line = "curl -s -o \"$OUT\" -w '%{http_code}\\n' -H 'x-api-key: abc' https://h/"
    outputs = ('-o "$OUT"',)
    assert command_problems(line, curl_outputs=outputs, forbid_key_literals=True) != []
    assert command_problems(line, curl_outputs=outputs) == []  # opt-in; the Caddy runbook is not


class TestFallbackPage:
    @pytest.fixture(scope="class")
    def note(self) -> str:
        return _read(_PAGE)

    def test_the_real_page_has_no_problems(self, note: str) -> None:
        assert _page_problems(note) == []

    @pytest.mark.parametrize(("old", "new"), _pairs(_PAGE_PLANTED))
    def test_planted_offenders_are_found(self, note: str, old: str, new: str) -> None:
        assert note.count(old) >= 1, old
        assert _page_problems(note.replace(old, new, 1)) != []

    def test_the_rules_rows_and_the_46_steps_are_stated(self, note: str) -> None:
        assert _missing(_PAGE_NEEDLES, note, _flat(note)) == []
        marks = [note.index(m) for m in _STEPS_46]  # risk's M1 (step 1 gone) fails here
        assert marks == sorted(marks)
        assert "Home" not in note and "sell the full balance" not in note  # risk's M2

    @needs_bash
    @pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")
    @pytest.mark.parametrize(
        ("body", "expected"),
        [
            ('{"detail":{"code":"flatten_incomplete"}}', "flatten_incomplete"),
            ('{"detail":"Not Found"}', "Not Found"),
            ('{"detail":[{"msg":"bad"}]}', '[{"msg":"bad"}]'),
        ],
    )
    def test_the_error_filter_prints_one_line_for_each_body_shape(
        self, note: str, tmp_path: Path, body: str, expected: str
    ) -> None:
        (tmp_path / "out.json").write_text(body)
        script = "jq -r -c '.detail.code? // .detail' out.json"
        assert script in _PAGE.read_text().replace('"$OUT"', "out.json")
        result = _bash("-c", script, env=dict(os.environ), cwd=tmp_path)
        assert (result.returncode, result.stdout.strip()) == (0, expected)

    @needs_bash
    def test_the_real_helpers_keep_keys_out_of_arguments_and_stale_bodies_out_of_reads(
        self, note: str, tmp_path: Path
    ) -> None:
        blocks = _fences(note)
        setup = next(b for b in blocks if "call_api()" in b).replace("<host>", "h.invalid")
        load = next(b for b in blocks if b.startswith("unset API_KEY ADMIN_KEY\nread -rs"))
        (tmp_path / "setup.sh").write_text(setup + "\n" + load + "\n", encoding="utf-8")
        rec = tmp_path / "rec"
        rec.mkdir()
        fake = tmp_path / "bin" / "curl"
        fake.parent.mkdir()
        fake.write_text(
            '#!/bin/bash\nn=$(ls "$REC"/argv* 2>/dev/null | wc -l)\n'
            'printf \'%s\\n\' "$@" > "$REC/argv$n"; env > "$REC/env$n"\n'
            'prev=""; for a in "$@"; do\n'
            "  case $prev in -o) o=$a ;;\n"
            '    -H) case $a in @*) cat "${a#@}" > "$REC/hdr$n" ;; esac ;; esac\n'
            "  prev=$a\ndone\n"
            "if [ -n \"${FAIL:-}\" ]; then printf '000\\n'; exit 7; fi\n"
            "printf '{\"latched\":true}' > \"$o\"; printf '200\\n'\n",
            encoding="utf-8",
        )
        fake.chmod(0o755)
        api_key, admin_key = secrets.token_hex(16), secrets.token_hex(16)
        script = (
            f"export API_KEY=stale-{secrets.token_hex(4)} ADMIN_KEY=stale-{secrets.token_hex(4)}\n"
            f'source "{tmp_path}/setup.sh" <<< "{api_key}"$\'\\n\'"{admin_key}"\n'
            "call_api GET /emergency/kill-switch\n"
            "call_admin POST /emergency/kill-switch -H 'X-Emergency-Reason: test'\n"
            "FAIL=1 call_api GET /runs/x\n"
            '[ -s "$OUT" ] && echo STALE || echo EMPTY\n'
            'echo "$OUT"; stat -c %a "$OUT"\n'
        )
        env = {
            "PATH": f"{fake.parent}:{os.environ['PATH']}",
            "REC": str(rec),
            "TMPDIR": str(tmp_path),
        }
        out = _bash("-c", script, env=env, cwd=tmp_path).stdout.split()
        assert out[:4] == ["200", "200", "000", "EMPTY"]
        assert out[4].startswith(str(tmp_path)) and out[5] == "600"  # TMPDIR honoured, mode 600
        assert not (tmp_path / "-").exists()
        files = {p.name: p.read_text() for p in rec.iterdir()}
        for key in (api_key, admin_key):
            assert not [n for n, body in files.items() if key in body and not n.startswith("hdr")]
        assert not [n for n, b in files.items() if n.startswith("env") and "stale-" in b]
        assert files["hdr0"] == f"X-API-Key: {api_key}\n"
        assert files["hdr1"] == f"X-Admin-Key: {admin_key}\n"
        assert "--max-time\n90" in files["argv0"] and "https://h.invalid/api/v1/" in files["argv0"]


# ---------------------------------------------------------------------------
# Part 2 of the auth runbook
# ---------------------------------------------------------------------------

_ECHOES = set(
    _lines(
        r"""
echo "exit=$?"
echo "env_local=$?"
echo tagged
echo "STOP: set R3COMMIT"
echo RUN-OK
echo "FAIL: no answer for $1"
echo "$v"
echo "FAIL: no log"
echo "now $(date -u +%FT%TZ)
echo "FAIL: no log lines in 24 h"
echo "FAIL: logs read failed"
"""
    )
)


def _part2_problems(part: str) -> list[str]:
    problems: list[str] = []
    for ln in part.splitlines():
        if "curl " in ln and "`" not in ln:
            ok_status = "-o /dev/null -w '%{http_code}\n'" in ln.replace("\\n", "\n")
            ok_status = ok_status and not re.search(r"\s-[A-Za-z]*[ivDOk]|--insecure", ln)
            ok_query = "127.0.0.1:9090" in ln and "| jq -r '" in ln and not _KEY_VAR.search(ln)
            if "hdrs" in ln and "curl -q " not in ln:  # CF-97-87: no curlrc on a key-bearing call
                problems.append(f"key-bearing curl without -q first: {ln.strip()}")
            if not (ok_status or ok_query) or _KEY_VAR.search(ln):
                problems.append(f"curl line: {ln.strip()}")
        if "| env_set " in ln and not re.match(
            r"^printf '%s\\n' (production|true|development|false) \| env_set "
            r"(TRADING_ENVIRONMENT|REQUIRE_API_AUTH)$",
            ln,
        ):
            problems.append(f"env_set line: {ln.strip()}")
    for echo in re.findall(r"\becho\b[^\n|&;'#]*(?:'[^']*')?", part):
        if echo.strip() not in _ECHOES:
            problems.append(f"echo: {echo.strip()}")
    for m in re.finditer(r"\bsections? (\d+\.\d+)", part):
        if not re.search(r"\.md|Part 1|this document", part[max(0, m.start() - 70) : m.end() + 40]):
            problems.append(f"a section reference without its document: {m.group(0)}")
    return problems


_PART2_NEEDLES = r"""
| 1 | **D12:**
| 4 | **V-9737-07:**
holds the API key and the admin key outside the server
(L-6)
re-opens the API
printf '%s\n' development | env_set TRADING_ENVIRONMENT
printf '%s\n' false | env_set REQUIRE_API_AUTH
`ENABLE_LIVE_TRADING` is not touched by R4
printf '%s\n' production | env_set TRADING_ENVIRONMENT
printf '%s\n' true | env_set REQUIRE_API_AUTH
printenv ENVIRONMENT TRADING_ENVIRONMENT REQUIRE_API_AUTH | wc -l           # deploying shell: expected 0
'.services.api.environment.ENVIRONMENT'                  # expected: production
'.services.api.environment.REQUIRE_API_AUTH'              # expected: true
https://<host>/api/v1/runs        # no key: expected 401
grep -c 'api.auth_disabled' || true )              # expected 0
out=$($DC logs --since 10m api 2>&1) || { echo "FAIL: logs read failed"; exit 1; }
unset API_KEY ADMIN_KEY<NL>API_KEY=$(grep
unset API_KEY ADMIN_KEY; rm -f "$OUT"
docker buildx imagetools inspect node:20.20.2-alpine3.23
none is unexpectedly `orphaned`
`TRADING_ENVIRONMENT=test` together with `REQUIRE_API_AUTH=false` also starts the api open
Never keep any of these lines on a server after the flip
the API docs pages and the `?api_key=` query parameter
**During a live incident do not roll back to regain control.**
docker images 'crypto-trading-bot/ui'
never from a shell variable
Do not run the keyless probes inside the 24 h window
`infra/caddy-validate.sh` (test 2)
`infra/CADDY-RUNBOOK.md` STEP 5
**a run restarts the window**
**Empty output or any error is a FAIL**
( set -eo pipefail<NL>q()
( set -eo pipefail; : "${DC:?DC is not set}"<NL>first=
q 'min_over_time(up{job="trading-bot-api"}[24h])'
q 'count_over_time(up{job="trading-bot-api"}[24h])'
q 'increase(api_auth_shadow_total{result="reject"}[24h])'
q 'increase(api_auth_shadow_total{result="missing"}[24h])'
`reject` and `missing` are **unchanged**
$DC logs --timestamps api
first=$($DC logs --timestamps api | sed -n 1p) || { echo "FAIL: logs read failed"; exit 1; }
ts=$(printf '%s\n' "$first" | awk 'match($0, /[0-9]+-[0-9]+-[0-9]+T[0-9:.]+Z/) {print substr($0, RSTART, RLENGTH)}'); echo "now $(date -u +%FT%TZ); oldest line read: ${ts:-unknown}"<NL>out=$($DC logs --since 24h api) || { echo "FAIL: logs read failed"; exit 1; }; [ -n "$out" ]
jq -r '"\(.path) \(.method) \(.reason)"'
v=$(curl -s -G 'http://127.0.0.1:9090/api/v1/query' --data-urlencode "query=$1" | jq -r '.data.result[].value[1]') && [ -n "$v" ] || { echo "FAIL: no answer for $1"; return 1; }
grep -c 'auth.would_reject'
sort | uniq -c
**restart the 24 h window**
### 8.6 Post-flip watch (7 days)
grouped by path and method
: "${DC:?DC is not set}"<NL>out=$($DC logs --timestamps --since 24h api) || { echo "FAIL: logs read failed"; exit 1; }
ts=$(printf '%s\n' "$out" | sed -n 1p | awk 'match($0, /[0-9]+-[0-9]+-[0-9]+T[0-9:.]+Z/) {print substr($0, RSTART, RLENGTH)}'); echo "now $(date -u +%FT%TZ); oldest line read: ${ts:-unknown}"<NL>printf '%s\n' "$out" | grep -cE
the first line printed is the current time and the timestamp of the oldest line the read covered
the first line shows the current time and the timestamp of the oldest line read
wait). `oldest line read: unknown` counts as FAIL: the read does not prove that the log covers the period being checked.
as in 7.1. `oldest line read: unknown` counts as FAIL: the read does not prove that the log covers the period being checked.
After an api recreate, extend the watch by a day.
grep -E 'auth\.(missing|invalid)_key'
grep -cE 'auth\.(missing|invalid)_key' || true
jq -R -r 'fromjson? | "\(.path) \(.method)"'
"""  # noqa: E501


def test_every_key_bearing_curl_of_the_switch_page_starts_with_q() -> None:
    lines = [ln for ln in _read(_SWITCH).splitlines() if "curl " in ln and "hdrs" in ln]
    assert len(lines) == 2 and all("curl -q -s " in ln for ln in lines)  # Part 1 and Part 2


class TestPart2:
    @pytest.fixture(scope="class")
    def part(self) -> str:
        text = _read(_SWITCH)
        return text[text.index(_PART2) :]

    def test_the_real_part_has_no_problems(self, part: str) -> None:
        assert _part2_problems(part) == []

    @pytest.mark.parametrize(
        "planted",
        [
            "curl -s https://<host>/api/v1/runs",
            "curl -s -o /dev/null -w '%{http_code}\\n' -H @<(hdrs api) https://<host>/api/v1/runs",
            "curl -s -q -o /dev/null -w '%{http_code}\\n' -H @<(hdrs api) https://h/api/v1/runs",
            "curl -sk -o /dev/null -w '%{http_code}\\n' https://<host>/api/v1/runs",
            "curl -s -o /dev/null -w '%{http_code}\\n' -H \"X-API-Key: $API_KEY\" https://h/",
            "printf '%s\\n' \"$API_KEY\" | env_set TRADING_ENVIRONMENT",
            "printf '%s\\n' test | env_set TRADING_ENVIRONMENT",
            'echo "$API_KEY"',
            "run the preflight of section 3.6 now",
        ],
    )
    def test_planted_offenders_are_found(self, planted: str) -> None:
        assert _part2_problems(planted) != []

    def test_the_gate_and_the_flip_are_pinned(self, part: str) -> None:
        assert _missing(_PART2_NEEDLES, part, _flat(part)) == []
        order = _lines(
            """
### 8.1
### 8.2
### 8.3
env_set TRADING_ENVIRONMENT
$DC config --quiet
### 8.4
$DC up -d --build api ui
### 8.5
### 8.6
## 9. Rollback
"""
        )
        positions = [part.index(m) for m in order]
        assert positions == sorted(positions)
        assert "$R3COMMIT" not in part[part.index("## 9. Rollback") :]

    def test_the_sample_count_follows_the_scrape_interval(self, part: str) -> None:
        interval = yaml.safe_load(_read(_ROOT / "infra" / "prometheus.yml"))["global"]
        seconds = int(str(interval["scrape_interval"]).rstrip("s"))
        expected = 86400 // seconds
        assert f"**{math.ceil(0.99 * expected)}**" in part
        assert f"the {expected} samples that the {seconds} s `scrape_interval`" in _flat(part)

    @needs_bash
    def test_the_g3_block_fails_instead_of_printing_zero(self, part: str, tmp_path: Path) -> None:
        block = next(b for b in _fences(part) if "grep -c 'auth.would_reject'" in b)
        fake = tmp_path / "fake_dc"
        fake.write_text(  # FAKE_WARN: the 24 h read gives a warning on stderr and no lines
            '#!/bin/bash\nif [ -n "$FAKE_WARN" ] && [[ "$*" == *--since* ]]; then\n'
            '  echo "warning: x" >&2; exit 0\nfi\ncat "$FAKE_LOG"\n'
        )
        fake.chmod(0o755)
        log = tmp_path / "log"
        hit = '{"event":"auth.would_reject","path":"/a","method":"GET","reason":"missing"}'
        base = {"PATH": os.environ["PATH"], "FAKE_LOG": str(log)}

        def run(dc: str | None, body: str, **extra: str) -> subprocess.CompletedProcess[str]:
            log.write_text(body)
            env = {**base, **extra, **({"DC": dc} if dc else {})}
            return _bash("-c", block, env=env, cwd=tmp_path)

        unset = run(None, hit + "\n")  # DC not set: must fail, must not print a count
        assert unset.returncode != 0 and not re.search(r"^0$", unset.stdout, re.M)
        assert run(str(fake), "").returncode != 0  # no log at all is a FAIL
        warned = run(str(fake), "2026-12-02T00:00:00Z api | ok\n", FAKE_WARN="1")  # not a log line
        assert warned.returncode != 0 and not re.search(r"^0$", warned.stdout, re.M)
        quiet = run(str(fake), "2026-12-02T00:00:00Z api | ok\n")
        assert quiet.returncode == 0 and re.search(r"^0$", quiet.stdout, re.M)
        assert (
            "oldest line read: 2026-12-02T00:00:00Z" in quiet.stdout
            and "api | ok" not in quiet.stdout
        )
        found = run(str(fake), "x | " + hit + "\n")
        assert found.returncode == 0 and "/a GET missing" in found.stdout
        bad = tmp_path / "bad_dc"
        bad.write_text("#!/bin/bash\nexit 1\n")
        bad.chmod(0o755)
        broken = run(str(bad), "")  # compose itself fails: an explicit FAIL, not a blank exit
        assert broken.returncode != 0 and "FAIL" in broken.stdout

    @needs_bash
    @pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")
    def test_the_86_watch_fails_loudly_and_counts_a_clean_day(
        self, part: str, tmp_path: Path
    ) -> None:
        block = next(b for b in _fences(part) if "fromjson?" in b)
        dc = tmp_path / "dc"
        dc.write_text(
            '#!/bin/bash\n[ -n "$FAKE_FAIL" ] && exit 1\n'
            '[ -n "$FAKE_WARN" ] && echo "warning: x" >&2\ncat "$FAKE_LOG"\n'
        )
        dc.chmod(0o755)
        log = tmp_path / "log"
        env = {"PATH": os.environ["PATH"], "DC": str(dc), "FAKE_LOG": str(log)}

        def run(body: str, **extra: str) -> subprocess.CompletedProcess[str]:
            log.write_text(body)
            return _bash("-c", block, env={**env, **extra}, cwd=tmp_path)

        failed = run("x\n", FAKE_FAIL="1")  # compose fails: FAIL on stdout, never blank
        assert failed.returncode == 1 and "FAIL: logs read failed" in failed.stdout
        assert run("").returncode == 1  # an empty log is a FAIL too
        warned = run("", FAKE_WARN="1")  # a compose warning on an empty read is not a clean day
        assert warned.returncode == 1 and "FAIL: no log lines" in warned.stdout
        clean = run("2026-12-03T00:00:00Z api | ok\n")
        assert clean.returncode == 0 and clean.stdout.splitlines()[0].endswith(
            "oldest line read: 2026-12-03T00:00:00Z"
        )
        assert clean.stdout.split()[-1] == "0"  # the first timestamp, then the count
        hit = '{"event":"auth.missing_key","path":"/a","method":"GET"}'
        found = run(f"api | {hit}\napi | {hit}\napi | not json auth.invalid_key\n")
        assert found.returncode == 0 and found.stdout.split()[-4:] == ["3", "2", "/a", "GET"]
        assert found.stdout.splitlines()[0].endswith(
            "oldest line read: unknown"
        )  # no timestamp, no payload
        leak = run(
            "2026-12-03T00:00:00Z api | 203.0.113.9 GET /x\n"
        )  # only the timestamp is printed
        assert "203.0.113.9" not in leak.stdout

    @needs_bash
    def test_the_85_log_checks_fail_instead_of_printing_zero(
        self, part: str, tmp_path: Path
    ) -> None:
        block = next(b for b in _fences(part) if "environment=production refused" in b)
        dc = tmp_path / "dc"
        dc.write_text('#!/bin/bash\n[ -n "$FAKE_FAIL" ] && exit 1\ncat "$FAKE_LOG"\n')
        dc.chmod(0o755)
        (tmp_path / "log").write_text("api | environment=production refused\napi | ok\n")
        env = {"PATH": os.environ["PATH"], "DC": str(dc), "FAKE_LOG": str(tmp_path / "log")}
        sub = "\n".join(block.splitlines()[:4])  # the two counts, before the curl lines
        seen = _bash("-c", sub, env=env, cwd=tmp_path)
        assert seen.stdout.split() == ["1", "0"] and seen.returncode == 0
        (tmp_path / "log").write_text("api | ok\n")  # nothing found: 0 and 0, and still exit 0
        quiet = _bash("-c", sub, env=env, cwd=tmp_path)
        assert quiet.stdout.split() == ["0", "0"] and quiet.returncode == 0
        failed = _bash("-c", sub, env={**env, "FAKE_FAIL": "1"}, cwd=tmp_path)
        assert failed.returncode == 1 and "FAIL: logs read failed" in failed.stdout
        assert "DC is not set" in _bash("-c", sub, env={"PATH": env["PATH"]}, cwd=tmp_path).stderr

    @needs_bash
    @pytest.mark.skipif(shutil.which("jq") is None, reason="jq is not installed")
    def test_the_g1_block_fails_on_an_empty_result(self, part: str, tmp_path: Path) -> None:
        block = next(b for b in _fences(part) if "q() {" in b)
        curl = tmp_path / "curl"
        curl.write_text('#!/bin/bash\ncat "$FAKE_JSON"\n')
        curl.chmod(0o755)
        env = {"PATH": f"{tmp_path}:{os.environ['PATH']}", "FAKE_JSON": str(tmp_path / "j")}

        def run(body: str) -> subprocess.CompletedProcess[str]:
            (tmp_path / "j").write_text(body)
            return _bash("-c", block, env=env, cwd=tmp_path)

        empty = run('{"data":{"result":[]}}')  # no series: a blank line and exit 0 before the pin
        assert empty.returncode != 0 and "FAIL: no answer" in empty.stdout
        full = run('{"data":{"result":[{"value":[0,"7"]}]}}')
        assert full.returncode == 0 and full.stdout.split() == ["7"] * 4


class TestReleaseTable:
    @pytest.fixture(scope="class")
    def section(self) -> str:
        text = _read(_DEPLOY)
        start = text.index("### 3.7 CF-97-37 (API key auth): the five releases")
        return text[start : text.index("## 4. Deploy", start)]

    def test_rows_and_rules(self, section: str) -> None:
        rows = [ln for ln in section.splitlines() if re.match(r"^\| (R[0-3]|\*\*R4\*\*) \|", ln)]
        assert [re.sub(r"\W", "", r.split("|")[1]) for r in rows] == ["R0", "R1", "R2", "R3", "R4"]
        r3_needles = r"""
**R3 deploys the last commit before 37-D(a).**
git diff --name-only f51ebf7..<R3 commit> -- apps packages infra
record its output in the deploy log
As of `e62f5ae`
`.gitignore` and Caddyfile comments only
the STOP item in section 3.3
"""
        r4_needles = r"""
D12
V-9737-07
V-9737-12
dashboard-cannot-stop-a-run.md
Record the Node image digest at deploy
exact Node tag
"""
        assert _missing(r3_needles, rows[3]) == [] and _missing(r4_needles, rows[4]) == []
        flat = _flat(section)
        assert "Merging the patch that contains R4 deploys nothing" in flat
        assert "it is not a tool for a live incident" in flat
        assert "**Status:** historical." in _read(_SWITCH).split(_PART2)[0]
        assert (
            "If the dashboard cannot stop a run, use `docs/runbooks/dashboard-cannot-stop" in flat
        )

    def test_the_page_is_linked_from_both_runbooks(self) -> None:
        assert "dashboard-cannot-stop-a-run.md" in _read(_SWITCH)
        assert "dashboard-cannot-stop-a-run.md" in _read(_DEPLOY)
