"""
tests/unit/test_cf9778_operator_docs.py
---------------------------------------
CF-97-78: the research size limit (`JOB_MAX_BAR_SYMBOLS`) in `.env.example` and deploy 3.8, the
research lines of the incident page (4.7) and the one-page R3/R4 operator briefing. The numbers,
codes, messages and hashes in the text must match the code and the other runbooks; planted
offenders prove each check. The briefing holds no command, so it needs no command pin.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from api.config import Settings

_ROOT = Path(__file__).resolve().parents[2]
_FILES = {
    "env": ".env.example",
    "deploy": "docs/runbooks/deploy-fase1-minimumset.md",
    "page": "docs/runbooks/dashboard-cannot-stop-a-run.md",
    "brief": "docs/runbooks/release-r3-r4-operator-briefing.md",
}
_SRC = {
    "bff": "apps/ui/src/lib/bff-routes.ts",
    "messages": "apps/ui/src/lib/api-refusals.ts",
    "size": "apps/api/services/research_size.py",
    "admission": "apps/api/services/admission.py",
    "optimize": "apps/api/routers/optimize.py",
    "optimizer": "packages/trading/optimizer.py",
    "compose": "infra/docker-compose.yml",
}


def _texts() -> dict[str, str]:
    return {k: (_ROOT / v).read_text("utf-8") for k, v in {**_FILES, **_SRC}.items()}


def _section(text: str, start: str, end: str) -> str:
    return text[text.index(start) : text.index(end, text.index(start) + 1)]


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
        out.append("env: the line must stay commented while compose does not forward it")
    if f"# JOB_MAX_BAR_SYMBOLS={default}" not in t["env"] or "1 to 500000" not in t["env"]:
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
        bad = r"25,?000|T0 tier limit" + (r"|100,?000" if name == "env" else "")
        if re.search(bad, text) or "compose override" in text.replace(
            "Do not create a compose override file", ""
        ):
            out.append(f"{name}: override advice, 25,000 or T0 wording is back")
    ips = re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", brief)
    if re.search(r"\.ts\.net\b|\b[A-Za-z]:\\|\\Users\\", brief) or set(ips) - {"127.0.0.1"}:
        out.append("the briefing names a tailnet host, an IPv4 address or a user path")
    if "ABORTED_KILL_SWITCH" not in t["optimizer"] or "JOB_MAX_BAR_SYMBOLS" in t["compose"]:
        out.append("the compose file now forwards the variable: update .env.example and 3.8")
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
The default is **50,000** (the CF-26-84 T2 limit next to a live run); the accepted range is 1 to 500,000.
**100,000** is planned as an explicit per-host override on a host without a live run, recorded in the deploy log. It becomes possible only when CF-97-94 adds the compose line.
Until CF-97-94 adds the compose line, no override is possible. Do not create a compose override file for it: the api environment must come only from `infra/docker-compose.yml`, which the section 3.3 render check reads.
prints nothing while the variable is not forwarded.
**The compose file does not forward this variable.**
A `.env` line reaches the api container only if the api `environment:` block in `infra/docker-compose.yml` references it as `${NAME}`. The container sees the block's key, which can differ from the `.env` name (for example `TRADING_ENVIRONMENT` in `.env` becomes `ENVIRONMENT` in the container). A `.env` line that no entry references has no effect on the api.
`$DC exec -T api printenv JOB_MAX_BAR_SYMBOLS`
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
A request without a valid key gets `401`
Do not clear the switch to run or diagnose research
Compose does not forward `JOB_MAX_BAR_SYMBOLS` from `.env`
A `.env` line reaches the api container only if the api `environment:` block in `infra/docker-compose.yml` references it as `${NAME}`. The container sees the block's key, which can differ from the `.env` name (for example `TRADING_ENVIRONMENT` in `.env` becomes `ENVIRONMENT` in the container). A `.env` line that no entry references has no effect on the api.
usually 10 to 25 s, up to a minute or more for a heavy strategy (75 s measured)
**Empty output or any error is a FAIL**
Keyless probes stay outside the 24 h window
pass `-q` first,
the oldest log line it read, then a count, then the grouped list
a first timestamp younger than 24 h means part of the day was not read
After an api recreate, extend the watch by a day.
Record the Node image digest at deploy
Never roll back during a live incident
100,000 is planned as an explicit per-host override on a host without a live run, possible only when CF-97-94 adds the compose line.
**D12:** deploy only with no live positions; the api restart orphans live runs (they are not resumed automatically).
Part 2 section 7 (V-9737-07, and the V-9737-12 gate G1\u2013G3). Do not start the flip from this page.
""",  # noqa: E501
    "env": """
does not forward this variable to the api container
(until CF-97-94 adds the compose line), so a value here has no effect and 50000 always applies. Do not create a compose override file for it. The line stays commented.
""",  # noqa: E501
}
_PLANTED = r"""
brief | deploy `e62f5ae`, ==> deploy `e62f5ad`,
brief | at most N bar-symbols ==> at most N bars
brief | The dashboard waits 305 s ==> The dashboard waits 70 s
brief | 50,000 bar-symbols ==> 100,000 bar-symbols
brief | (range 1 to 500,000) ==> (range 1 to 5,000,000)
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
brief | 100,000 is planned as ==> 100,000 is allowed as
brief | ## 1. R3 ==> ## 1. R3 (see https://host.tail1234.ts.net)
brief | ## 2. What arrives ==> ## 2. What arrives (10.0.0.5)
brief | ## 3. The flip ==> ## 3. The flip (C:\\Users\\x)
deploy | Do not create a compose override file for it: ==> Create a compose override file for it:
deploy | which the section 3.3 render check reads ==> which nobody reads
deploy | It becomes possible only when CF-97-94 adds the compose line. ==> Set 25,000 on a T0 tier limit host.
env | Do not create a compose override file for it. ==> Create a compose override file for it.
env | The line stays commented. ==> The line stays commented. Use 25000.
brief | `e62f5ae`, the last ==> `e62f5ae` and `abc1234`, the last
page | measured 75 s ==> measured 7 s
page | The dashboard waits up to 305 s ==> The dashboard waits up to 70 s
page | `optimize.aborted_kill_switch` ==> `optimize.stopped`
page | run research off the server ==> run research on the server
deploy | default is **50,000** ==> default is **100,000**
deploy | **The compose file does not forward this variable.** ==> Compose forwards this variable.
deploy | `$DC exec -T api printenv JOB_MAX_BAR_SYMBOLS` ==> `$DC exec -T api printenv`
env | # JOB_MAX_BAR_SYMBOLS=50000 ==> JOB_MAX_BAR_SYMBOLS=100000
env | accepted range 1 to 500000 ==> accepted range 1 to 5000
"""  # noqa: E501


def _needle_problems(t: dict[str, str]) -> list[str]:
    flat = {
        "d38": " ".join(_section(t["deploy"], "### 3.8 ", "\n---\n").split()),
        "page": " ".join(_section(t["page"], "### 4.7 ", "## 5. ").split()),
        "brief": " ".join(t["brief"].split()),
        "env": " ".join(t["env"].replace("\n#", "\n").split()),
    }
    return [
        f"{name}: {n}"
        for name, needles in _NEEDLES.items()
        for n in needles.strip().splitlines()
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
