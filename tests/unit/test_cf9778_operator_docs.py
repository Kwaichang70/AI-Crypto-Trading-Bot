"""
tests/unit/test_cf9778_operator_docs.py
---------------------------------------
CF-97-78: the research size limit (`JOB_MAX_BAR_SYMBOLS`) in `.env.example` and deploy 3.8, the
research lines of the incident page (4.7) and the one-page R3/R4 operator briefing. The numbers,
codes, messages and hashes in the text must match the code and the other runbooks; planted
offenders prove each check. The briefing holds no command, so it needs no command pin.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from api.config import Settings
from api.services import live_presence

_ROOT = Path(__file__).resolve().parents[2]
_FILES = {
    "env": ".env.example",
    "deploy": "docs/runbooks/deploy-fase1-minimumset.md",
    "page": "docs/runbooks/dashboard-cannot-stop-a-run.md",
    "brief": "docs/runbooks/release-r3-r4-operator-briefing.md",
    "cf2401": "docs/runbooks/cf2401-live-context.md",
}
_SRC = {
    "bff": "apps/ui/src/lib/bff-routes.ts",
    "messages": "apps/ui/src/lib/api-refusals.ts",
    "size": "apps/api/services/research_size.py",
    "admission": "apps/api/services/admission.py",
    "optimize": "apps/api/routers/optimize.py",
    "optimizer": "packages/trading/optimizer.py",
    "compose": "infra/docker-compose.yml",
    "claude": "packages/trading/CLAUDE.md",
    "runs": "apps/api/routers/runs.py",
    "research_tx": "apps/api/db/research_tx.py",
    "live": "apps/api/services/live_presence.py",
    "dockerfile": "infra/Dockerfile.api",
    "config": "apps/api/config.py",
}


def _texts() -> dict[str, str]:
    return {k: (_ROOT / v).read_text("utf-8") for k, v in {**_FILES, **_SRC}.items()}


def _section(text: str, start: str, end: str) -> str:
    return text[text.index(start) : text.index(end, text.index(start) + 1)]


def _bounds(name: str) -> tuple[int, int]:
    meta = Settings.model_fields[name].metadata
    ge, le = (next(getattr(m, k) for m in meta if hasattr(m, k)) for k in ("ge", "le"))
    return ge, le


_META = Settings.model_fields["db_application_name"].metadata
_NAME = next(m.pattern for m in _META if hasattr(m, "pattern"))
_CLS, _LEN = _NAME[1 : _NAME.index("{")], re.search(r"\{1,(\d+)\}", _NAME)[1]  # type: ignore[index]
_ST, _LK = _bounds("db_research_statement_timeout_s"), _bounds("db_research_lock_timeout_s")
_AWK = (
    'awk \'{n++} /^[0-9]+$/ && $1>=1 && $1<=50000 {ok=1} END{print (ok && n==1 ? "ok" : "FAIL")}\''
)
_CHECKS = (
    f"$DC config --format json | jq -r '.services.api.environment.JOB_MAX_BAR_SYMBOLS' | {_AWK}",
    f"$DC exec -T api printenv JOB_MAX_BAR_SYMBOLS | {_AWK}",
    "$DC config --format json | jq -r '.services.api.environment | "
    "[.DB_RESEARCH_STATEMENT_TIMEOUT_S, .DB_RESEARCH_LOCK_TIMEOUT_S, .DB_APPLICATION_NAME] | @tsv'"
    " | awk -F'\\t' '{n++} $1 ~ /^[0-9]+$/ "
    f"&& $2 ~ /^[0-9]+$/ && $1>={_ST[0]} && $1<={_ST[1]} && $2>={_LK[0]} && $2<={_LK[1]} && $2<$1 "
    f"&& $3 ~ /^{_CLS}+$/ && length($3)<={_LEN} {{ok=1}} "
    'END{print (ok && n==1 ? "ok" : "FAIL")}\'',
)
_EXIT = "If a `$DC` command prints an `.env` parse error (for example `unterminated quoted value` or `Invalid template`), do not copy the error text into the deploy log or a chat: it can contain the value of that `.env` line. Write only `exit=N`, and fix the line in `.env` privately."  # noqa: E501
_READERS = re.compile(  # CF-97-90 part 2: other ways to read the environment in 3.8
    r"\benviron\b|sh\s+-c\b|declare\s+-p\b|\becho\b.*JOB_MAX_BAR_SYMBOLS"
    r"|JOB_MAX_BAR_SYMBOLS.*\becho\b|docker[ -]compose(?![.\w-]).*\bconfig\b|\$\{DC\}"
    r"|\$DC(?:\s+-\S+(?:\s+[^\s-]\S*)?)*\s+config\b"
    r"|\bcat\b.*\.env\b"
)
_SET_BACK = re.compile(r"set (?:it|the value) back|set back to 50,?000", re.I)


def _problems(t: dict[str, str]) -> list[str]:
    out: list[str] = []
    field = Settings.model_fields["job_max_bar_symbols"]
    default = field.default
    top = next(m.le for m in field.metadata if hasattr(m, "le"))
    s38 = _section(t["deploy"], "### 3.8 ", "\n---\n")
    s47 = _section(t["page"], "### 4.7 ", "## 5. ")
    s37 = _section(t["deploy"], "### 3.7 ", "### 3.8 ")
    brief = " ".join(t["brief"].split())
    page, d38 = " ".join(s47.split()), " ".join(s38.split())
    for name, text in (("brief", brief), ("deploy 3.8", d38)):
        for number in (f"{default:,}", f"{top:,}", "100,000"):
            if number not in text:
                out.append(f"{name}: the number {number} is missing")
    if re.search(r"^JOB_MAX_BAR_SYMBOLS=", t["env"], re.M):
        out.append("env: the example line stays commented at the default")
    if f"# JOB_MAX_BAR_SYMBOLS={default}" not in t["env"] or "1 to 100000" not in t["env"]:
        out.append("env: the default or the range differs from Settings")
    budget = re.search(r'route\("POST", "optimize", (\d+)\)', t["bff"])
    if not budget or any(f"{budget.group(1)} s" not in x for x in (page, brief)):
        out.append("the dashboard's optimisation budget differs from bff-routes.ts")
    for code, where in (
        ("job_too_large", "size"),
        ("kill_switch_active", "admission"),
        ("aborted_kill_switch", "messages"),
    ):
        if f"`{code}`" not in brief or code not in t[where]:
            out.append(f"the code {code} is missing in the briefing or in {where}")
    if (
        "optimize.aborted_kill_switch" not in t["optimize"]
        or "optimize.aborted_kill_switch" not in page
    ):
        out.append("the log event differs from the code")
    if "env_file" in yaml.safe_load(t["compose"])["services"]["api"]:  # the general sentence
        out.append("the api service now has an env_file: the .env sentences are no longer true")
    api_env = yaml.safe_load(t["compose"])["services"]["api"]["environment"]
    if not str(api_env.get("ENVIRONMENT", "")).startswith("${TRADING_ENVIRONMENT"):
        out.append("the ENVIRONMENT/TRADING_ENVIRONMENT example is no longer true in compose")
    for name, text in (("env", t["env"]), ("deploy 3.8", d38), ("brief", brief)):
        if name == "env":  # only the exact rule sentence may name 100,000
            text = (
                " ".join(text.replace("\n#", "\n").split())
                .replace(" ".join(_rule()[0].split()), "")
                .replace(f"1 to {top}", "")
            )  # the range clause names the bound as 100000
        bad = r"25,?000|T0 tier limit" + (r"|100,?000" if name == "env" else "")
        if re.search(bad, text) or "compose override" in text.replace(
            "Do not create a compose override file", ""
        ):
            out.append(f"{name}: override advice, 25,000 or T0 wording is back")
    ips = re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", brief)
    if re.search(r"\.ts\.net\b|\b[A-Za-z]:\\|\\Users\\", brief) or set(ips) - {"127.0.0.1"}:
        out.append("the briefing names a tailnet host, an IPv4 address or a user path")
    forwards = [ln for ln in t["compose"].splitlines() if "JOB_MAX_BAR_SYMBOLS" in ln]
    if (
        len(forwards) != 1
        or api_env.get("JOB_MAX_BAR_SYMBOLS") != f"${{JOB_MAX_BAR_SYMBOLS:-{default}}}"
    ):
        out.append("compose must forward the variable once, with the Settings default (CF-97-94)")
    for (
        ln
    ) in s38.splitlines():  # prose or fenced: nothing but the three checks may read the environment
        rest = re.sub("|".join(map(re.escape, _CHECKS)), "", ln)
        if _READERS.search(rest) or re.search(
            r"printenv|\bjq\b|\$DC config|inspect|grep|(?<![.\w])env\b", rest
        ):
            out.append(f"deploy 3.8: an environment reader outside the three checks: {ln[:50]}")
    for name, key in (
        ("research_job_running", "runs"),
        ("optimize.aborted_live_run", "optimize"),
        ("live_run_present", "live"),
        ("live_run_starting", "live"),
        ("live_state_unknown", "size"),
        ("research.limit_clamped", "size"),
        ("research.limit_override_armed", "size"),
        ("db_timeout", "research_tx"),
        ("57014", "research_tx"),
        ("admission_slot_held", "admission"),
    ):
        if name not in t[key]:
            out.append(f"the code no longer has {name}")
    for a, b in (("### 3.3 ", "### 3.4 "), ("### 3.4 ", "### 3.5 "), ("### 3.8 ", "\n---\n")):
        if _EXIT not in " ".join(_section(t["deploy"], a, b).split()):  # SE-9794-04
            out.append(f"deploy {a}: the .env parse-error sentence is missing")
    for name in ("env", "deploy", "brief", "claude", "cf2401", "config"):  # CR2-97104-02
        if _SET_BACK.search(" ".join(t[name].replace("\n#", "\n").split())):
            out.append(f"{name}: the old set-back instruction is back")
    if t["runs"].count('"Retry-After": "5"') < 2 or '"Retry-After": "5"' not in t["research_tx"]:
        out.append("a Retry-After of 5 changed in the code")
    if "ABORTED_KILL_SWITCH" not in t["optimizer"]:
        out.append("the optimizer no longer defines ABORTED_KILL_SWITCH")
    for message in (
        "The kill switch is on: backtests, optimizations and model training are refused",
        "This request is too large: the server accepts at most",
        "bar-symbols (bars \u00d7 symbols). Reduce the date range or the number of symbols.",
        "The optimization was stopped because the kill switch was turned on. Nothing was saved.",
    ):
        if message not in t["messages"] or message not in t["brief"]:
            out.append(f"the briefing and api-refusals.ts differ on: {message[:40]}")
    if "e62f5ae" not in brief or "e62f5ae" not in s37:
        out.append("the R3 target e62f5ae is not in both the briefing and deploy 3.7")
    hashes = set(re.findall(r"`([0-9a-f]{7})`", t["brief"]))
    out += [f"hash {h} is not in deploy 3.7" for h in sorted(hashes) if h not in s37]
    out += [
        f"missing link target {n}"
        for n in re.findall(r"`([\w-]+\.md)`", t["brief"])
        if not (_ROOT / "docs/runbooks" / n).exists()
    ]
    if re.search(
        r"```|\$DC|\bcurl\b|\bwget\b|docker compose|/home/|/Users/|\.invalid|<host>", t["brief"]
    ):
        out.append("the briefing must hold no command, host or personal path")
    if len(t["brief"].splitlines()) > 60 or "release-r3-r4-operator-briefing.md" not in s37:
        out.append("the briefing is longer than one page or is not linked from 3.7")
    return out + _needle_problems(t)


_NEEDLES = {
    "d38": """
`JOB_MAX_BAR_SYMBOLS` bar-symbols (bars times symbols) with `422` and code `job_too_large`
The default is **50,000** (the CF-26-84 T2 limit next to a live run); the accepted range is 1 to 100,000.
forwards the variable to the api container as `JOB_MAX_BAR_SYMBOLS: ${JOB_MAX_BAR_SYMBOLS:-50000}`
with no line, or an empty line, in `.env` the value is 50,000.
A new value applies only when the api restarts, so D12 applies to that restart. Do not create a compose override file for it: the api environment must come only from `infra/docker-compose.yml`, which the section 3.3 render check reads.
After editing `.env` and before the next compose `up` of any service (an `up` of the ui may also recreate the api when its environment changed, because the ui depends on the api), check the rendered value without printing it:
The filter checks the default limit, 50,000. If this host's value is above 50,000 (at most 100,000, recorded in the deploy log), use `$1<=100000` instead of `$1<=50000` in both checks; the value does not have to be set back before a live run is created or promoted, because the api caps research at 50,000 automatically while a live run exists.
With the limit above 50,000, a live create or promote can be refused (409, try again after a few seconds) while a large research job finishes its current step: one backtest, or one optimisation combination.
about 90 seconds of computation on our test machine; longer on a slower server, or while price history that is not yet stored locally is being downloaded.
A large optimisation stops at its next step so the live run can start.
research above 50,000 stays refused, and a large optimisation stops, for 120 seconds, even if the live request is not retried.
Resume, stop, emergency stop and the kill switch are never refused because of research or this limit. A resume is never refused because of research or this limit: a large backtest that is already running finishes next to the resumed run (about 90 seconds of computation on our test machine), and a large optimisation stops at its next step. `momentum_breakout` and `sl_tp_reversion` were not timed (CF-97-110).
409 `research_job_running` (a live create or promote was refused; `Retry-After: 5`); 409 `aborted_live_run` (a large optimisation was stopped for a live run; log event `optimize.aborted_live_run`; nothing is saved); 422 `job_too_large` with `max_bar_symbols` 50,000 and a `reason`: `live_run_present`
`live_run_starting` (a live create or promote is in flight or was refused in the last 120 seconds) or `live_state_unknown`
the log line `research.limit_clamped` for each such refusal, and at every start with a limit above 50,000 the warning `research.limit_override_armed` with `configured` and `floor`.
Before creating or promoting a live run on a host whose value is above 50,000 (H-97101-01): with no live run on the host (none running, resuming or orphaned), raise the value (at most 100,000, recorded in the deploy log), restart the api (D12 applies), and run both checks with `$1<=100000`. Then run one backtest of 1 \u00d7 100,000 bar-symbols with the slowest strategy you use, on a symbol and period whose price history is not yet stored on this host, and record its total duration in the deploy log. That figure is this host's longest delay for a live create or promote.
Keep the defaults unless a measured persist needs more: raising them weakens the bound on a dead research backend, lowering them makes large research fail.
ends with 503 `db_timeout` and `Retry-After: 5`; try again or make the request smaller.
SQLSTATE 57014, a server-side statement cancel
stops the api at start, as a wrong `JOB_MAX_BAR_SYMBOLS` does. A bad value also stops the migration step that runs before the api: it cannot read the settings, `alembic.ini` sets no database URL, and it ends with `RuntimeError: Database URL not configured`; the validation error that names the setting is printed just above it, and the container exits.
Write a plain whole number, with no `$` and no quotes, next to both timeouts. After editing `.env` and before the next compose `up`, check the three research database settings without printing them:
a plain name, no `$`, no quotes, visible to every database role; the migration step adds `-migrate`; a runbook query that filters on the name must use the same value
so `$DC ps` shows it restarting
**A wrong value stops the api from starting.**
(for example `0`, `100001`, `abc`)
shows a validation error that names `job_max_bar_symbols`
restart the api as the recovery sentence of the STOP item in section 3.3 does (D12 applies)
A `.env` line reaches the api container only if the api `environment:` block in `infra/docker-compose.yml` references it as `${NAME}`. The container sees the block's key, which can differ from the `.env` name (for example `TRADING_ENVIRONMENT` in `.env` becomes `ENVIRONMENT` in the container). A `.env` line that no entry references has no effect on the api.
refused with `409` and code `kill_switch_active`, by design
`409` and code `aborted_kill_switch`; backtests and ML jobs that were already running finish
""",  # noqa: E501
    "page": """
### 4.7 Research while the kill switch is latched
Do not clear the switch to run research or to diagnose it
run research off the server
usually 10 to 25 s, and up to a minute or more for a heavy strategy on one long symbol
measured 75 s for `momentum_breakout`, 1 symbol, 50,000 bars
Nothing is saved; run it again after the clear.
The log event `optimize.aborted_kill_switch` is the evidence either way.
Backtests and ML jobs that were already running finish.
""",
    "brief": """
deploy `e62f5ae`, the last commit before 37-D(a)
do the STOP item of `deploy-fase1-minimumset.md`, section 3.3, first
a viewer account is read-only
the stop-run route has a bucket of its own
an image-looking path no longer skips it
check the session and role before anything about the request
So any script or tool that used the API without a key breaks
Do not clear the switch to run or diagnose research
The limit is 50,000 bar-symbols (range 1 to 100,000).
the api. See `deploy-fase1-minimumset.md`, section 3.8.
Compose forwards `JOB_MAX_BAR_SYMBOLS` from `.env` with default 50,000.
with the limit above 50,000 a live create or promote can be refused (409 `research_job_running`, try again after a few seconds)
resume, stop, emergency stop and the kill switch are never refused because of research or this limit
A `.env` line reaches the api container only if the api `environment:` block in `infra/docker-compose.yml` references it as `${NAME}`. The container sees the block's key, which can differ from the `.env` name (for example `TRADING_ENVIRONMENT` in `.env` becomes `ENVIRONMENT` in the container). A `.env` line that no entry references has no effect on the api.
usually 10 to 25 s, up to a minute or more for a heavy strategy (75 s measured)
**Empty output or any error is a FAIL**
Keyless probes stay outside the 24 h window
pass `-q` first,
Its output is the current time and the timestamp of the oldest log line it read, then a count, then the grouped list
a first timestamp younger than 24 h means part of the day was not read
After an api recreate, extend the watch by a day.
Record the Node image digest at deploy
Never roll back during a live incident
**D12:** deploy only with no live positions; the api restart orphans live runs (they are not resumed automatically).
Part 2 section 7 (V-9737-07, and the V-9737-12 gate G1\u2013G3). Do not start the flip from this page.
""",  # noqa: E501
    "env": """
a plain name, no $ and no quotes, visible to every database role. A query that filters on the name must use the same value; the migration step appends -migrate.
the server cancels a statement after
stops the api at start. A bad value also stops the migration step that runs before the api: it cannot read the settings, alembic.ini sets no database URL, and it ends with RuntimeError: Database URL not configured; the validation error that names the setting is printed just above it, and the container exits; check the rendered values with the ok/FAIL check in deploy runbook 3.8 (it prints no value).
Default 50000 (the CF-26-84 T2 limit next to a live run); accepted range 1 to 100000.
forwards this variable to the api container with default 50000.
Do not create a compose override file for it. The line stays commented at the default.
""",  # noqa: E501
    "dep": """
A research database session of the old api process can still hold a lock for a short time after a crash or a recreate.
D12 still applies, so deploy a migration only with no live positions.
the block below reads the last 300 lines of the api log once
Its first line is the count of `latch_state_unknown` lines and must be `0`
out=$($DC logs --tail 300 api 2>&1) || { echo "FAIL: logs read failed"; exit 1; }; [ -n "$out" ] || { echo "FAIL: no log lines read"; exit 1; }
printf '%s\\n' "$out" | grep -c latch_state_unknown || true
printf '%s\\n' "$out" | awk 'index($0, "\\"event\\": \\"container.created\\"") {n=NR; next} {l[NR]=$0} END {if (!n) print "note: no start marker in the last 300 lines; the whole tail is checked"; for (i=n+1; i<=NR; i++) if (tolower(l[i]) ~ /error|critical/) print l[i]; for (i=1; i<n; i++) if (tolower(l[i]) ~ /error|critical/) e++; if (e) print "earlier: " e " ERROR/CRITICAL line(s) before the last start"}' )
It then prints nothing unexplained: it reads only the lines after the last start, the api's `"event": "container.created"` line
`FAIL` means the log was not read: the boot is not checked.
it also prints `earlier: N ERROR/CRITICAL line(s) before the last start` when there are such lines, without showing them
If the check reports earlier lines, read them with `$DC logs --tail 300 api | grep -i -E 'error|critical'`; do not paste them into the deploy log or a chat: write only the count and the explanation.
One or two `Exception terminating connection` ERROR lines right before a shutdown are the known cancel of a running research request at the end of the 25 s shutdown grace (CF-97-100). Before the last start, only the one or two `Exception terminating connection` lines within the 25 seconds before a planned stop are this known case; any other ERROR or CRITICAL line before the last start still needs an explanation
""",  # noqa: E501
    "cf2401": """
An in-flight backtest or optimisation can keep the shutdown waiting up to 25 s, during which stop, emergency stop and the kill switch are unreachable and the engines still run. Press the kill switch before the stop and check that no research request is in flight with the check below.
if out=$($DC exec -T api curl -fsS --max-time 5 http://localhost:8000/metrics); then printf '%s\n' "$out" | grep '^trading_admission_slot_held ' || echo "absent: no research request since the last start"; else echo "FAIL: metrics not read"; fi
A printed `trading_admission_slot_held 0.0` (the value 0) or `absent` means no research request is in flight; `1.0` means one is; `FAIL` means unknown: wait, or check the dashboard.
""",  # noqa: E501
    "claude": """
`JOB_MAX_BAR_SYMBOLS`, default 50 000, range 1 to 100 000)
`infra/docker-compose.yml` forwards the variable (default 50 000). The api accepts 1 to 100,000,
""",
}
_PLANTED = r"""
brief | deploy `e62f5ae`, ==> deploy `e62f5ad`,
brief | at most N bar-symbols ==> at most N bars
brief | The dashboard waits 305 s ==> The dashboard waits 70 s
brief | 50,000 bar-symbols ==> 100,000 bar-symbols
brief | (range 1 to 100,000) ==> (range 1 to 500,000)
brief | `job_too_large` ==> `too_large`
brief | usually 10 to 25 s ==> usually 10 to 25 min
brief | **Empty output or any error is a FAIL** ==> Empty output is fine
brief | the oldest log line it read, then a count ==> a count
brief | ## 3. The flip ==> ## 3. The flip<NL>```bash<NL>$DC up -d api<NL>```
brief | `api-key-auth-switch.md`, section 7.1 ==> `no-such-runbook.md`, section 7.1
brief | A `.env` line that no entry references has no effect on the api. ==> A `.env` line works.
brief | which can differ from the `.env` name ==> which equals the `.env` name
brief | **D12:** deploy only with no live positions ==> **D12:** deploy at any time
brief | Do not start the flip from this page. ==> Start the flip from this page.
brief | Record a value above 50,000 in the deploy log. ==> Record nothing in the deploy log.
brief | stays refused for 120 seconds ==> stays refused for 20 seconds
brief | are never refused ==> are refused too
brief | with no `$` and no quotes ==> with quotes
brief | ## 1. R3 ==> ## 1. R3 (see https://host.tail1234.ts.net)
brief | ## 2. What arrives ==> ## 2. What arrives (10.0.0.5)
brief | ## 3. The flip ==> ## 3. The flip (C:\\Users\\x)
deploy | Do not create a compose override file for it: ==> Create a compose override file for it:
deploy | which the section 3.3 render check reads ==> which nobody reads
deploy | the value is 50,000. ==> the value is 50,000. Set 25,000 on a T0 tier limit host.
deploy | caps research at 50,000 automatically, and a live ==> caps research at 100,000 automatically, and a live
deploy | The api accepts 1 to 100,000 ==> The api accepts 1 to 500,000
deploy | outside 1 to 100,000 ==> outside 1 to 500,000
deploy | bounds 1 and 100,000 ==> bounds 1 and 500,000
deploy | so `$DC ps` shows it restarting ==> so `$DC ps` shows it running
deploy | $1<=50000 ==> $1<=100000
deploy | The filter checks the default limit, 50,000. ==> The filter checks the live limit, 50,000.
deploy | about 90 seconds ==> about 9 seconds
deploy | for 120 seconds, even ==> for 20 seconds, even
deploy | the kill switch are never refused because of ==> the kill switch are refused because of
deploy | 409 `aborted_live_run` ==> 409 `aborted_kill_switch`
deploy | `live_state_unknown` (the ==> `live_state_known` (the
deploy | record its total duration in the deploy log ==> record nothing
deploy | `momentum_breakout` and `sl_tp_reversion` were not timed ==> `momentum_breakout` and `sl_tp_reversion` were timed
deploy | 503 `db_timeout` and `Retry-After: 5` ==> 500 and `Retry-After: 50`
deploy | a server-side statement cancel ==> a client-side cancel
deploy | (5 to 600, default 15) ==> (5 to 600, default 30)
deploy | 5 seconds (lock) or 15 seconds (statement) ==> 50 seconds (lock) or 15 seconds (statement)
deploy | any other ERROR or CRITICAL line before the last start still needs an explanation ==> any other ERROR or CRITICAL line before the last start is ignored
cf2401 | keep the shutdown waiting up to 25 s ==> keep the shutdown waiting up to 5 s
env | name, no $ and no quotes, visible to every database role. ==> name.
env | (1 to 60, default 5 ==> (1 to 600, default 5
deploy | before the next compose `up` of any service ==> before any `$DC up`
deploy | It must print `ok`. ==> It must print `ok`. Run `printenv | grep JOB_MAX`.
deploy | It must print `ok`. ==> It must print `ok`. Run `env | grep JOB_MAX`.
deploy | It must print `ok`. ==> It must print `ok`. Run `jq '.services.api.environment'`.
deploy | It must print `ok`. ==> It must print `ok`. Run `$DC config | grep JOB_MAX`.
deploy | It must print `ok`. ==> It must print `ok`. Run `docker inspect --format '{{.Config.Env}}'`.
deploy | It must print `ok`. ==> It must print `ok`. Run `printenv JOB_MAX_BAR_SYMBOLS | awk '{print $0}'`.
deploy | It must print `ok`. ==> It must print `ok`. Run printenv JOB_MAX_BAR_SYMBOLS now.
deploy | It must print `ok`. ==> It must print `ok`. Run `grep JOB_MAX .env`.
deploy | It must print `ok`. ==> It must print `ok`. Run `$DC config --quiet`.
deploy | It must print `ok`. ==> It must print `ok`. Run `env`.
deploy | what to know and what to record. ==> what to know and what to record.<NL>```bash<NL>env | grep JOB<NL>```
deploy | n==1 ==> n>=1
deploy | JOB_MAX_BAR_SYMBOLS' | awk ==> JOB_MAX_BAR_SYMBOLS' #
deploy | so D12 applies to that restart ==> so nothing else applies
env | Do not create a compose override file for it. ==> Create a compose override file for it.
env | Do not create a compose override file for it. ==> Set 100000 for a big host. Do not create a compose override file for it.
env | Do not create a compose override file for it. ==> Set 100,000 for a big host. Do not create a compose override file for it.
env | stays commented at the default. ==> stays commented. Use 25000.
brief | `e62f5ae`, the last ==> `e62f5ae` and `abc1234`, the last
page | measured 75 s ==> measured 7 s
page | The dashboard waits up to 305 s ==> The dashboard waits up to 70 s
page | `optimize.aborted_kill_switch` ==> `optimize.stopped`
page | run research off the server ==> run research on the server
deploy | default is **50,000** ==> default is **100,000**
deploy | **A wrong value stops the api from starting.** ==> A wrong value is ignored.
compose | ${JOB_MAX_BAR_SYMBOLS:-50000}   # research ==> ${JOB_MAX_BAR_SYMBOLS:-100000}   # research
compose | JOB_MAX_BAR_SYMBOLS:          ${JOB_MAX_BAR_SYMBOLS:-50000}   # research size limit (bar-symbols)<NL> ==> # gone<NL>
compose | TRUSTED_PROXY_COUNT: ${TRUSTED_PROXY_COUNT:-1}<NL> ==> TRUSTED_PROXY_COUNT: ${TRUSTED_PROXY_COUNT:-1}<NL>      JOB_MAX_BAR_SYMBOLS: ${JOB_MAX_BAR_SYMBOLS:-100000}<NL>
claude | the CF-26-84 T2 upper bound; ==> the CF-26-84 T2 lower bound;
deploy | a value outside that range makes it refuse to start ==> a value outside that range is clamped
env | Write a plain whole number ==> Write any number
deploy | printenv JOB_MAX_BAR_SYMBOLS | awk ==> printenv JOB_MAX_BAR_SYMBOLS #
deploy | the ui depends on the api ==> the ui is independent
deploy | It must print `ok`. ==> It must print `ok`. Read /proc/1/environ.
deploy | It must print `ok`. ==> It must print `ok`. Run `sh -c true`.
deploy | It must print `ok`. ==> It must print `ok`. Run `declare -p`.
deploy | It must print `ok`. ==> It must print `ok`. Run `echo $JOB_MAX_BAR_SYMBOLS`.
deploy | It must print `ok`. ==> It must print `ok`. Run `x=$JOB_MAX_BAR_SYMBOLS; echo $x`.
deploy | It must print `ok`. ==> It must print `ok`. Run `docker compose -f x.yml config`.
deploy | It must print `ok`. ==> It must print `ok`. Run `${DC} ps`.
deploy | It must print `ok`. ==> It must print `ok`. Run `$DC -f x.yml config`.
deploy | It must print `ok`. ==> It must print `ok`. Run `cat .env`.
deploy | Write only `exit=N`, ==> Copy the error text,
cf2401 | --max-time 5 ==> --max-time 50
cf2401 | echo "FAIL: metrics not read" ==> echo "none"
deploy | Before creating or promoting a live run on a host whose ==> Before running with a value above 50,000 on a host whose
deploy | with no live run on the host ==> on the host
deploy | .DB_APPLICATION_NAME] | @tsv' ==> .DB_APPLICATION_NAME] | @csv'
deploy | A new value applies only ==> Set it back to 50,000 or lower before a live run is created or promoted. A new value applies only
brief | Compose forwards `JOB_MAX_BAR_SYMBOLS` ==> Set the value back to 50,000 or lower before a live run is created or promoted. Compose forwards `JOB_MAX_BAR_SYMBOLS`
env | Do not create a compose override file for it. ==> Set back to 50,000 or lower before a live run. Do not create a compose override file for it.
claude | The fixed 500 000 ceiling ==> Set it back to 50,000 or lower before a live run is created or promoted. The fixed 500 000 ceiling
deploy | - A `.env` line reaches the api container ==> - Set back to 50,000 or lower before a live run is created or promoted.<NL>- A `.env` line reaches the api container
deploy | D12 still applies, so deploy a migration ==> Set the value back to 50,000 or lower before a live run is created. D12 still applies, so deploy a migration
cf2401 | - **After a SIGKILL.** ==> - Set it back to 50,000 or lower before a live run is created.<NL>- **After a SIGKILL.**
env | # JOB_MAX_BAR_SYMBOLS=50000 ==> JOB_MAX_BAR_SYMBOLS=100000
env | accepted range 1 to 100000 ==> accepted range 1 to 5000
config | the CF-26-84 T2 upper bound, ==> set it back to 50,000 before a live run; the upper bound,
"""  # noqa: E501


def _rule() -> tuple[str, str, str]:
    field = Settings.model_fields["job_max_bar_symbols"]
    ge = next(m.ge for m in field.metadata if hasattr(m, "ge"))
    le = next(m.le for m in field.metadata if hasattr(m, "le"))
    rule = (
        f"The api accepts {ge} to {le:,}, the CF-26-84 T2 upper bound; a value outside that "
        "range makes it refuse to start. Record a value above "
        f"{live_presence.LIVE_FLOOR:,} in the deploy log. While a live run exists the api caps "
        f"research at {live_presence.LIVE_FLOOR:,} "
        "automatically, and a live create or promote can be refused (409, try again after a few "
        "seconds) while a larger research job finishes its current step. Write a plain whole "
        "number, with no `$` and no quotes; a `${NAME}` value would copy another variable into "
        "the api."
    )
    return rule, f"outside {ge} to {le:,}", f"bounds {ge} and {le:,}"


def _span(name: str) -> str:
    ge, le = _bounds(name)
    return f"({ge} to {le}, default {Settings.model_fields[name].default}"


def _needle_problems(t: dict[str, str]) -> list[str]:
    flat = {
        "d38": " ".join(_section(t["deploy"], "### 3.8 ", "\n---\n").split()),
        "page": " ".join(_section(t["page"], "### 4.7 ", "## 5. ").split()),
        "brief": " ".join(t["brief"].split()),
        "dep": " ".join(t["deploy"].split()),
        "cf2401": " ".join(t["cf2401"].split()),
        "claude": " ".join(t["claude"].split()),
        "env": " ".join(t["env"].replace("\n#", "\n").split()),
    }
    rule, outside, bounds = _rule()
    grace = re.search(r'"--timeout-graceful-shutdown", "(\d+)"', t["dockerfile"])
    stmt, lock = _span("db_research_statement_timeout_s"), _span("db_research_lock_timeout_s")
    pend, ttl = int(live_presence.PENDING_S), int(live_presence.INTENT_TTL_S)
    dl = Settings.model_fields["db_research_lock_timeout_s"].default
    ds = Settings.model_fields["db_research_statement_timeout_s"].default
    _default = Settings.model_fields["db_application_name"].default
    extra = {
        "d38": [
            rule,
            outside,
            bounds,
            *(f"`{c}`" for c in _CHECKS),
            f"`DB_RESEARCH_STATEMENT_TIMEOUT_S` {stmt}",
            f"`DB_RESEARCH_LOCK_TIMEOUT_S` {lock}",
            f"for {pend} seconds",
            f"last {ttl} seconds",
            f"`{_CHECKS[2]}` must print `ok`.",
            f"(default `{_default}`, a plain name",
        ],
        "brief": [rule, f"stays refused for {pend} seconds"],
        "env": [
            rule,
            f"DB_RESEARCH_STATEMENT_TIMEOUT_S seconds {stmt}",
            f"DB_RESEARCH_LOCK_TIMEOUT_S seconds {lock}",
            f"(1 to {_LEN} characters of A-Z a-z 0-9 _ . -)",
            f"DB_APPLICATION_NAME={_default}",
            f"no quotes. DB_RESEARCH_STATEMENT_TIMEOUT_S={ds}",
            f"no quotes. DB_RESEARCH_LOCK_TIMEOUT_S={dl}",
        ],
        "claude": [rule],
        "dep": [
            f"{grace and grace.group(1)} s shutdown grace",
            f"bound that wait to {dl} seconds (lock) or {ds} seconds (statement)",
            f"within the {grace and grace.group(1)} seconds before a planned stop",
        ],
        "cf2401": [f"waiting up to {grace and grace.group(1)} s"],
    }
    return [
        f"{name}: {n}"
        for name, needles in _NEEDLES.items()
        for n in needles.strip().splitlines() + extra.get(name, [])
        if " ".join(n.split()) not in flat[name]
    ]


def _planted_cases() -> list[tuple[str, str, str]]:
    rows = [r.split(" | ", 1) for r in _PLANTED.strip().splitlines()]
    return [(k, *rest.split(" ==> ")) for k, rest in rows]  # type: ignore[misc]


class TestOperatorDocs:
    def test_the_real_texts_have_no_problems(self) -> None:
        assert _problems(_texts()) == []

    def test_the_new_facts_are_pinned(self) -> None:
        assert _needle_problems(_texts()) == []

    @pytest.mark.parametrize(("key", "old", "new"), _planted_cases())
    def test_planted_offenders_are_found(self, key: str, old: str, new: str) -> None:
        t = _texts()
        text = t[key]
        old, new = old.replace("<NL>", "\n"), new.replace("<NL>", "\n")
        assert old in text, old
        t[key] = text.replace(old, new, 1)
        assert _problems(t) != []

    @pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")
    def test_the_admission_slot_and_boot_checks_behave(self, tmp_path: Path) -> None:
        t = _texts()
        slot = re.search(r"^\s*(if out=.*; fi)$", t["cf2401"], re.M)[1]  # type: ignore[index]
        boot = re.search(
            r"```bash\n(  \( set -o pipefail.*?latch_state_unknown.*?)\n  ```", t["deploy"], re.S
        )[1]  # type: ignore[index]
        dc = tmp_path / "dc"
        dc.write_text(  # curl exits $FAKE_RC; without "--max-time 5" the stub says so
            '#!/bin/bash\n[ "$1" != exec ] || [[ "$*" == *"--max-time 5 "* ]] || '
            "{ echo no-timeout; exit 0; }\n"
            '[ -z "$FAKE_RC" ] || exit "$FAKE_RC"\n[ -z "$FAKE_WARN" ] || echo "warning: x" >&2\n'
            '[ "$1" != logs ] || { [ -e "$FAKE.n" ] && exit 0; touch "$FAKE.n"; }\ncat "$FAKE"\n'
        )
        dc.chmod(0o755)

        def run(cmd: str, body: str, **extra: str) -> str:
            (tmp_path / "f").write_text(body)
            (tmp_path / "f.n").unlink(
                missing_ok=True
            )  # the stub answers a second logs call with nothing
            env = {"PATH": os.environ["PATH"], "DC": str(dc), "FAKE": str(tmp_path / "f"), **extra}
            return subprocess.run(  # noqa: S603 - fixed argv, test-owned script text
                [shutil.which("bash") or "bash", "-c", cmd], env=env, capture_output=True, text=True
            ).stdout

        g = "# TYPE trading_admission_slot_held gauge\ntrading_admission_slot_held "
        assert run(slot, g + "0.0\n") == "trading_admission_slot_held 0.0\n"
        assert run(slot, g + "1.0\n") == "trading_admission_slot_held 1.0\n"
        assert run(slot, "trading_other 1.0\n").startswith("absent: no research request")
        assert all(
            run(slot, "", FAKE_RC=rc) == "FAIL: metrics not read\n" for rc in "7 22 28".split()
        )
        z, m = "0\n", '{"event": "container.created"}'
        early = "earlier: {} ERROR/CRITICAL line(s) before the last start\n"
        assert run(boot, f"ERROR old\n{m}\nERROR new\nok\n") == z + "ERROR new\n" + early.format(1)
        assert run(boot, f"ERROR old\n{m}\nok\n") == z + early.format(1)  # only before: counted
        assert run(boot, f"{m}\nERROR a\n{m}\nok\n") == z + early.format(1)  # the last start wins
        assert run(boot, f"ERROR a\nCRITICAL b\n{m}\nok\n") == z + early.format(2)
        assert run(boot, "CRITICAL x\nok\n").endswith("is checked\nCRITICAL x\n")  # no marker
        assert run(boot, f"latch_state_unknown\n{m}\nlatch_state_unknown\n") == "2\n"  # one read
        spoof = '{"event": "GET /container.created HTTP/1.1"}'  # a request path is not a start
        assert run(boot, f"{m}\nERROR a\n{spoof}\nok\n") == z + "ERROR a\n"
        assert run(boot, "") == "FAIL: no log lines read\n"
        assert run(boot, "ok\n", FAKE_RC="1") == "FAIL: logs read failed\n"
        assert run(boot, "ok\n", DC="") == ""  # DC unset: the guard stops it, nothing on stdout
        assert run(boot, f"ERROR a\n{m}\nok\n", FAKE_WARN="1") == z + early.format(1)  # stderr
