"""
tests/unit/test_cf9737_r4_flip.py
----------------------------------
CF-97-37 patch 37-D(a) (release R4, infra and pins): static pins, no docker daemon. They cover the
compose defaults and what may feed the api (no env_file, DEBUG or RATE_LIMIT_ENABLED), the
development override, the exact Node tag against the lockfile, the Dockerfile.api warning, the
deploy checklist STOP item and the compose-up inventory. Every pin also runs against planted
offenders (``old ==> new`` tables); keys are built per run.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from pathlib import Path
from typing import Any

import pytest
import yaml

from api.config import Settings

_ROOT = Path(__file__).resolve().parents[2]
_COMPOSE = _ROOT / "infra" / "docker-compose.yml"
_DOCKERFILE_UI = _ROOT / "infra" / "Dockerfile.ui"
_DOCKERFILE_API = _ROOT / "infra" / "Dockerfile.api"
_ENV_EXAMPLE = _ROOT / ".env.example"
_DEPLOY = _ROOT / "docs" / "runbooks" / "deploy-fase1-minimumset.md"
_LOCK = _ROOT / "apps" / "ui" / "package-lock.json"
_PACKAGE = _ROOT / "apps" / "ui" / "package.json"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _flat(text: str) -> str:
    return " ".join(text.split())


def _comment_text(text: str) -> str:
    """The text of a file with the leading ``#`` of each line removed, flattened."""
    return _flat("\n".join(ln.lstrip().lstrip("#").strip() for ln in text.splitlines()))


def _pairs(table: str) -> list[tuple[str, str]]:
    """Planted offenders: one ``old ==> new`` per line (``<NL>`` is a newline)."""
    rows = (r.replace("<NL>", "\n").split(" ==> ") for r in table.strip("\n").splitlines())
    return [(old, "" if new == "<EMPTY>" else new) for old, new in rows]


def _planted(path: Path, old: str, new: str) -> str:
    text = _read(path)
    assert text.count(old) == 1, old
    return text.replace(old, new)


# ---------------------------------------------------------------------------
# 1. Compose defaults and the development override
# ---------------------------------------------------------------------------

_DEFAULT = re.compile(r"^\$\{(?P<name>[A-Z_]+)(?P<op>:?[-?=+])(?P<default>[^}]*)\}$")


def _compose_problems(text: str) -> list[str]:
    """Everything wrong with the R4 defaults in this compose text (empty = ok)."""
    problems: list[str] = []
    services = yaml.safe_load(text)["services"]
    env = services["api"]["environment"]
    for key, name, default in (
        ("REQUIRE_API_AUTH", "REQUIRE_API_AUTH", "true"),
        ("ENVIRONMENT", "TRADING_ENVIRONMENT", "production"),
        ("ENABLE_LIVE_TRADING", "ENABLE_LIVE_TRADING", "false"),
    ):
        m = _DEFAULT.match(str(env.get(key, "")))
        if not m or (m["name"], m["op"], m["default"]) != (name, ":-", default):
            problems.append(f"api {key} must be ${{{name}:-{default}}}, got {env.get(key)!r}")
    if not str(env.get("API_KEY_HASH", "")).startswith("${API_KEY_HASH:?"):
        problems.append("api API_KEY_HASH must stay required (:?)")
    if not str(services["ui"]["environment"].get("API_KEY", "")).startswith("${API_KEY:?"):
        problems.append("ui API_KEY must stay required (:?)")
    if any("env_file" in service for service in services.values() if isinstance(service, dict)):
        problems.append("no service may use env_file (every .env key would reach the container)")
    problems += [
        f"api must not get {name} from compose (the code default applies)"
        for name in ("DEBUG", "RATE_LIMIT_ENABLED")
        if name in env
    ]
    args = services["ui"]["build"].get("args") or {}
    problems += [f"ui build arg {a} would override the Node pin" for a in args if "NODE" in a]
    return problems


_COMPOSE_PLANTED = r"""
${REQUIRE_API_AUTH:-true} ==> ${REQUIRE_API_AUTH:-false}
${REQUIRE_API_AUTH:-true} ==> ${REQUIRE_API_AUTH-true}
${REQUIRE_API_AUTH:-true} ==> ${REQUIRE_API_AUTH}
${TRADING_ENVIRONMENT:-production} ==> ${TRADING_ENVIRONMENT:-development}
${TRADING_ENVIRONMENT:-production} ==> ${TRADING_ENVIRONMENT:-test}
${TRADING_ENVIRONMENT:-production} ==> ${ENVIRONMENT:-production}
${ENABLE_LIVE_TRADING:-false} ==> ${ENABLE_LIVE_TRADING:-true}
${API_KEY_HASH:? ==> ${API_KEY_HASH:-
${API_KEY:? ==> ${API_KEY:-
    restart: unless-stopped<NL>    # SEC-011 ==>     env_file: ../.env<NL>    # SEC-011
      LOG_LEVEL:         ${LOG_LEVEL:-info}<NL> ==>       DEBUG: ${DEBUG:-true}<NL>
      LOG_LEVEL:         ${LOG_LEVEL:-info}<NL> ==>       RATE_LIMIT_ENABLED: ${RATE_LIMIT_ENABLED:-false}<NL>
        NEXT_PUBLIC_API_URL: ${NEXT_PUBLIC_API_URL-}<NL> ==>         NODE_VERSION: ${NODE_VERSION:-latest}<NL>
"""  # noqa: E501


class TestComposeDefaults:
    def test_the_real_compose_has_no_problems(self) -> None:
        assert _compose_problems(_read(_COMPOSE)) == []

    @pytest.mark.parametrize(("old", "new"), _pairs(_COMPOSE_PLANTED))
    def test_planted_compose_offenders_are_found(self, old: str, new: str) -> None:
        assert _compose_problems(_planted(_COMPOSE, old, new)) != []

    def test_there_is_no_compose_level_development_override(self) -> None:
        # The development override is two explicit .env lines, never a file compose picks up.
        names = "docker-compose.override.yml docker-compose.override.yaml compose.override.yml"
        names += " compose.override.yaml docker-compose.dev.yml docker-compose.local.yml"
        for base in (_ROOT / "infra", _ROOT):
            assert [n for n in names.split() if (base / n).exists()] == []
        assert "profiles:" not in _read(_COMPOSE)

    def test_the_compose_comment_names_both_lines_of_the_override(self) -> None:
        flat = _flat(_read(_COMPOSE))
        assert "TRADING_ENVIRONMENT=development together with REQUIRE_API_AUTH=false" in flat
        assert "There is no compose-level dev default" in flat
        assert "an API_KEY_HASH that is not on the weak-key denylist" in flat
        assert "strong API_KEY_HASH" not in flat


def _env_example_problems(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines()]
    active = [ln for ln in lines if ln and not ln.startswith("#")]
    problems = [
        f"active line opens the API: {ln}"
        for ln in active
        if re.match(r"REQUIRE_API_AUTH=(?!true$)", ln) or ln.startswith("TRADING_ENVIRONMENT=")
    ]
    if "REQUIRE_API_AUTH=true" not in active:
        problems.append("REQUIRE_API_AUTH=true must be an active line")
    if "# TRADING_ENVIRONMENT=development" not in lines:
        problems.append("missing the commented override line # TRADING_ENVIRONMENT=development")
    return problems


class TestEnvExample:
    def test_the_real_example_has_no_problems(self) -> None:
        assert _env_example_problems(_read(_ENV_EXAMPLE)) == []

    @pytest.mark.parametrize(
        ("old", "new"),
        _pairs(
            r"""
REQUIRE_API_AUTH=true<NL> ==> REQUIRE_API_AUTH=false<NL>
REQUIRE_API_AUTH=true<NL> ==> REQUIRE_API_AUTH=<NL>
# TRADING_ENVIRONMENT=development<NL> ==> TRADING_ENVIRONMENT=development<NL>
# TRADING_ENVIRONMENT=development<NL> ==> <EMPTY>
"""
        ),
    )
    def test_planted_example_offenders_are_found(self, old: str, new: str) -> None:
        assert _env_example_problems(_planted(_ENV_EXAMPLE, old, new)) != []

    def test_the_example_says_both_lines_are_needed_and_test_also_opens(self) -> None:
        flat = _comment_text(_read(_ENV_EXAMPLE))
        assert "set BOTH of these, explicitly" in flat
        assert "With only REQUIRE_API_AUTH=false the api refuses to start" in flat
        # R-37D-06 (SE-37D-05): only production is validated, so test plus false is open too.
        assert "TRADING_ENVIRONMENT=test together with REQUIRE_API_AUTH=false also starts" in flat
        assert "only production is validated" in flat


class TestSettingsMeetTheComposeDefaults:
    """The pairs compose can produce that the older file does not cover (keys built per run)."""

    @pytest.fixture(autouse=True)
    def _clean_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # The isolation of test_cf9737_settings_environment.py, plus the keys: a shell that
        # exports any of these must not change the outcome.
        names = "ENVIRONMENT REQUIRE_API_AUTH API_KEY_HASH ADMIN_API_KEY DEBUG RATE_LIMIT_ENABLED"
        for name in names.split():
            monkeypatch.delenv(name, raising=False)

    @staticmethod
    def _settings(**over: Any) -> Settings:
        key = secrets.token_hex(16)
        base: dict[str, Any] = {
            "api_key_hash": hashlib.sha256(key.encode()).hexdigest(),
            "admin_api_key": secrets.token_hex(16),
            "database_url": "postgresql+asyncpg://x:x@localhost:5432/x",
        }
        return Settings(_env_file=None, **{**base, **over})

    @pytest.mark.parametrize("environment", ["development", "test"])
    def test_the_open_pair_starts_only_outside_production(self, environment: str) -> None:
        s = self._settings(environment=environment, require_api_auth=False)
        assert (s.environment, s.require_api_auth) == (environment, False)

    def test_development_with_auth_on_keeps_auth_on(self) -> None:
        assert self._settings(environment="development", require_api_auth=True).require_api_auth


# ---------------------------------------------------------------------------
# 2. The ui image: exact Node tag against the lockfile
# ---------------------------------------------------------------------------


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(p) for p in text.split("."))


def _required_node(lock: dict[str, Any]) -> tuple[int, ...]:
    """The highest lower bound over every ``engines.node`` of the lockfile.

    A range with ``||`` is read as its loosest clause; each clause gives its first version
    (``>=20.18.1`` -> 20.18.1, ``^20.19.0`` -> 20.19.0, ``18`` -> 18.0.0, ``*`` -> 0.0.0).
    """
    highest: tuple[int, ...] = (0, 0, 0)
    for package in lock["packages"].values():
        spec = (package.get("engines") or {}).get("node")
        if not spec:
            continue
        clause_minimums: list[tuple[int, ...]] = []
        for clause in re.split(r"\s*\|\|\s*", spec):
            lower = re.sub(r"<=?\s*v?[\d.*x]+", "", clause)  # an upper bound is not a minimum
            m = re.search(r"(\d+)(?:\.(\d+|\*))?(?:\.(\d+|\*))?", lower)
            parts = [int(g) if g and g != "*" else 0 for g in (m.groups() if m else ())]
            clause_minimums.append(tuple([*parts, 0, 0, 0][:3]))
        highest = max(highest, min(clause_minimums))
    return highest


def _node_problems(dockerfile: str, lock: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    node = re.findall(r"^ARG NODE_VERSION=(\S+)$", dockerfile, re.M)
    alpine = re.findall(r"^ARG ALPINE_VERSION=(\S+)$", dockerfile, re.M)
    if len(node) != 1 or not re.fullmatch(r"\d+\.\d+\.\d+", node[0]):
        problems.append(f"NODE_VERSION must be one exact x.y.z, got {node}")
    if len(alpine) != 1 or not re.fullmatch(r"\d+\.\d+", alpine[0]):
        problems.append(f"ALPINE_VERSION must be one exact x.y, got {alpine}")
    froms = re.findall(r"^FROM (\S+)(?: AS \w+)?$", dockerfile, re.M)
    allowed = re.compile(
        r"node:\$\{NODE_VERSION\}-alpine\$\{ALPINE_VERSION\}(@sha256:[0-9a-f]{64})?"
    )
    if len(froms) < 4 or not all(
        allowed.fullmatch(f) or f in ("base", "deps", "builder") for f in froms
    ):
        problems.append(f"every image FROM must be the pinned node tag, got {froms}")
    if sum(1 for f in froms if allowed.fullmatch(f)) < 2:
        problems.append("base and runner must both use the pinned tag")
    needed = _required_node(lock)
    if node and re.fullmatch(r"\d+\.\d+\.\d+", node[0]) and _version(node[0]) < needed:
        problems.append(f"Node {node[0]} is older than the lockfile requires {needed}")
    return problems


_NODE_PLANTED = r"""
ARG NODE_VERSION=20.20.2 ==> ARG NODE_VERSION=20
ARG NODE_VERSION=20.20.2 ==> ARG NODE_VERSION=20.18.0
ARG NODE_VERSION=20.20.2 ==> ARG NODE_VERSION=lts
ARG ALPINE_VERSION=3.23 ==> ARG ALPINE_VERSION=3
FROM node:${NODE_VERSION}-alpine${ALPINE_VERSION} AS base ==> FROM node:20-alpine AS base
FROM node:${NODE_VERSION}-alpine${ALPINE_VERSION} AS runner ==> FROM node:${NODE_VERSION}-alpine AS runner
FROM node:${NODE_VERSION}-alpine${ALPINE_VERSION} AS runner ==> FROM node:latest AS runner
"""  # noqa: E501


class TestNodePin:
    @pytest.fixture(scope="class")
    def lock(self) -> dict[str, Any]:
        return json.loads(_read(_LOCK))

    def test_the_real_dockerfile_has_no_problems(self, lock: dict[str, Any]) -> None:
        assert _node_problems(_read(_DOCKERFILE_UI), lock) == []
        assert _required_node(lock) >= (20, 18, 1)  # undici 7.30.2 alone needs 20.18.1

    def test_the_lock_and_the_manifest_agree_on_undici(self, lock: dict[str, Any]) -> None:
        pinned = json.loads(_read(_PACKAGE))["dependencies"]["undici"]
        assert pinned == lock["packages"]["node_modules/undici"]["version"]
        assert re.fullmatch(r"\d+\.\d+\.\d+", pinned), "undici must be an exact version"

    @pytest.mark.parametrize(("old", "new"), _pairs(_NODE_PLANTED))
    def test_planted_dockerfile_offenders_are_found(
        self, lock: dict[str, Any], old: str, new: str
    ) -> None:
        assert _node_problems(_planted(_DOCKERFILE_UI, old, new), lock) != []

    @pytest.mark.parametrize("spec", [">=22.0.0", "^20.21.0 || ^22.0.0", ">= 21", "20.21.*"])
    def test_a_higher_requirement_anywhere_in_the_lockfile_is_found(
        self, lock: dict[str, Any], spec: str
    ) -> None:
        # R-37D-07: not only undici's entry counts; a planted package with a higher engine does.
        extra = {"node_modules/planted": {"engines": {"node": spec}}}
        planted = {"packages": {**lock["packages"], **extra}}
        assert _node_problems(_read(_DOCKERFILE_UI), planted) != []

    @pytest.mark.parametrize("spec", ["<21", "<=20.5.0", ">=18 <21", "<22.0.0 || <21"])
    def test_an_upper_bound_is_not_read_as_a_minimum(self, spec: str) -> None:
        lock = {"packages": {"node_modules/x": {"engines": {"node": spec}}}}
        assert _required_node(lock) <= (18, 0, 0)

    def test_a_union_range_is_read_as_its_loosest_clause(self) -> None:
        spec = "^18.18.0 || ^20.9.0 || >=21"
        assert _required_node({"packages": {"x": {"engines": {"node": spec}}}}) == (18, 18, 0)

    def test_the_dockerfile_never_declares_the_keys(self) -> None:
        code = "\n".join(ln.split("#", 1)[0] for ln in _read(_DOCKERFILE_UI).splitlines())
        assert not re.search(r"^\s*(ARG|ENV)\s+\S*API_KEY", code, re.M)


# ---------------------------------------------------------------------------
# 3. Dockerfile.api: the warning against docker run --env-file with a production .env
# ---------------------------------------------------------------------------


def _dockerfile_api_problems(text: str) -> list[str]:
    flat = _flat(text)
    needles = (
        "NEVER `docker run --env-file <production .env>`",
        "hands the container every secret",
        "bypasses the compose mapping",
        "OPEN API",
        "docker compose -f infra/docker-compose.yml up api",
    )
    problems = [f"missing: {m}" for m in needles if m not in flat]
    if re.search(r"docker run[^\n]*--env-file\s+\.env\b", text):
        problems.append("an example runs docker with the production .env")
    return problems


class TestDockerfileApiComment:
    def test_the_real_comment_has_no_problems(self) -> None:
        assert _dockerfile_api_problems(_read(_DOCKERFILE_API)) == []

    @pytest.mark.parametrize(
        ("old", "new"),
        _pairs(
            r"""
docker run --env-file ./dev.env ==> docker run --env-file .env
NEVER `docker run --env-file <production .env>` ==> Avoid `docker run --env-file <production .env>`
OPEN API ==> open server
"""
        ),
    )
    def test_planted_offenders_are_found(self, old: str, new: str) -> None:
        assert _dockerfile_api_problems(_planted(_DOCKERFILE_API, old, new)) != []


# ---------------------------------------------------------------------------
# 4. The deploy checklist STOP item (R-37D-01, -30, -32)
# ---------------------------------------------------------------------------

_STOP = "- [ ] **STOP: write both environment lines"
_STOP_NEEDLES = (
    "**STOP:",
    "Any other count: **STOP**",
    "grep -c '^TRADING_ENVIRONMENT=' \"$DEPLOY_DIR/.env\"      # must print 1",
    "grep -c '^REQUIRE_API_AUTH=' \"$DEPLOY_DIR/.env\"         # must print 1",
    "printf '%s\\n' development | env_set TRADING_ENVIRONMENT",
    "printf '%s\\n' false | env_set REQUIRE_API_AUTH",
    "(`production` and `true`)",
    "printenv ENVIRONMENT TRADING_ENVIRONMENT REQUIRE_API_AUTH | wc -l      # expected 0",
    "$DC config --format json | jq -r '.services.api.environment | "
    "[.ENVIRONMENT, .REQUIRE_API_AUTH] | @tsv'",
    '"development, tab, false"',
    '"production, tab, true"',
    "**Skipped, and `environment=production refused` in `$DC logs api`:**",
    "then `$DC up -d api` (D12: live runs come back `orphaned`",
    "fallback page 4.4 or 4.6",
    "**before any `up`**",
    "**R3 deploy rule:**",
    "the last commit before 37-D(a)",
)


def _stop_item_problems(text: str) -> list[str]:
    section = text[text.index("### 3.3 Environment inventory") : text.index("### 3.4 ")]
    if _STOP not in section:
        return ["the STOP item is missing from section 3.3 (it must come before 3.4)"]
    item = section[section.index(_STOP) :]
    problems = [f"missing: {n}" for n in _STOP_NEEDLES if n not in item]
    if "printenv ENVIRONMENT" in item and "| @tsv" in item:
        if item.index("printenv ENVIRONMENT") > item.index("| @tsv"):
            problems.append("the printenv guard must come before the render")
    return problems


_STOP_PLANTED = r"""
**STOP: write both environment lines ==> **Note: write both environment lines
Any other count: **STOP** ==> Any other count: carry on
grep -c '^TRADING_ENVIRONMENT=' ==> grep -c '^TRADING_ENV='
grep -c '^REQUIRE_API_AUTH=' "$DEPLOY_DIR/.env"         # must print 1 ==> <EMPTY>
printf '%s\n' development | env_set TRADING_ENVIRONMENT ==> true
printf '%s\n' false | env_set REQUIRE_API_AUTH ==> true
**before any `up`** ==> afterwards
**R3 deploy rule:** ==> **Note:**
[.ENVIRONMENT, .REQUIRE_API_AUTH] | @tsv ==> [.ENVIRONMENT] | @tsv
| wc -l      # expected 0 ==> | wc -l      # expected 1
  printenv ENVIRONMENT TRADING_ENVIRONMENT REQUIRE_API_AUTH | wc -l      # expected 0<NL> ==> <EMPTY>
"production, tab, true" ==> "production, tab"
**Skipped, and `environment=production refused` ==> **Skipped, and the api is up
"""  # noqa: E501


class TestDeployStopItem:
    def test_the_real_item_has_no_problems(self) -> None:
        assert _stop_item_problems(_read(_DEPLOY)) == []

    def test_the_pointer_from_3_7_exists(self) -> None:
        text = _read(_DEPLOY)
        section = text[text.index("### 3.7 CF-97-37") : text.index("## 4. Deploy")]
        assert "the STOP item in section 3.3" in section
        assert "api-key-auth-switch.md" in section

    @pytest.mark.parametrize(("old", "new"), _pairs(_STOP_PLANTED))
    def test_planted_offenders_are_found(self, old: str, new: str) -> None:
        assert _stop_item_problems(_planted(_DEPLOY, old, new)) != []

    def test_an_item_moved_after_the_sync_is_found(self) -> None:
        text = _read(_DEPLOY)
        start, end = text.index(_STOP), text.index("### 3.4 ")
        moved = (text[:start] + text[end:]).replace("### 3.5 ", text[start:end] + "### 3.5 ", 1)
        assert _stop_item_problems(moved) != []


# ---------------------------------------------------------------------------
# 5. Every compose-up command that can deploy a tree carries the STOP pointer (R-37D-31)
# ---------------------------------------------------------------------------

_UP = re.compile(r"(?:docker[ -]compose|\$DC)\b[^\n]*\bup\b")
_POINTER = re.compile(r"STOP item[^\n]*section 3\.3")
_HEADING = re.compile(r"#{1,6} ")
# file | heading prefix | why a compose-up in that section is not a deploy of a new tree
_ALLOW_TABLE = """
api-key-auth-switch.md | ### 3.4 Sync the files | Part 1: the historical R2 procedure
api-key-auth-switch.md | ## 4. Rollback | Part 1: the historical R2 rollback
api-key-auth-switch.md | ### 8.4 Deploy | Part 2 8.3 writes and checks both values just before
api-key-auth-switch.md | ## 9. Rollback | rollback writes both values explicitly
api-key-auth-switch.md | ## 10. Rotating | restarts the same tree; both lines exist
caddy-metrics-block.md | ## 2. Verify | recreates caddy only, no tree is synced
cf2401-live-context.md | ## 6. Shadow evidence | prose about the log level, no tree is deployed
cf2401-live-context.md | ## 9. Boot and shutdown | prose about stop semantics
deploy-fase1-minimumset.md | ### 3.8 | prose: only the rule sentence says "up to"; no up command
deploy-fase1-minimumset.md | ### 3.3 Environment | the STOP item itself (its recovery sentence)
deploy-fase1-minimumset.md | ### 6.2 Procedure | rollback to the previous tree
deploy-fase1-minimumset.md | ### 10.10 Rollback note | rollback to the previous tree
deploy-fase1-minimumset.md | ### 11.10 Rollback note | rollback to the previous tree
smoke-roundtrip-mechanics-test.md | ### 2d. | same tree, applies a .env change
smoke-roundtrip-mechanics-test.md | ### 4c. | same tree, applies a .env change
smoke-roundtrip-mechanics-test.md | ### 4e. | same tree, applies a .env change
api-key-auth-switch.md | ## 2. The hazard | prose, Part 1: when compose reads .env, no command
grafana-admin-password.md | ## 1. What changed | prose about a behaviour change, no tree is deployed
infra/CADDY-RUNBOOK.md | # Caddy Reverse Proxy | prose warning not to run it before STEP 0
infra/CADDY-RUNBOOK.md | ## STEP 2a | prose: validate first; the STEP 3 pointer guards the deploy
infra/CADDY-RUNBOOK.md | ## STEP 4 | rebuilds the ui after a .env edit, no tree is synced
infra/CADDY-RUNBOOK.md | ## Rollback procedure | rollback of the deployed tree
"""
_ALLOW = {
    (f if f.startswith("infra/") else f"docs/runbooks/{f}", h): why
    for f, h, why in (r.split(" | ") for r in _ALLOW_TABLE.strip().splitlines())
}


def _compose_up_problems(texts: dict[str, str]) -> list[str]:
    """Each compose-up command needs the STOP pointer earlier in its section, or an allow entry."""
    problems: list[str] = []
    for name, text in texts.items():
        heading, start, fenced = "", 0, False
        lines = text.splitlines()
        for i, ln in enumerate(lines):
            if ln.lstrip().startswith("```"):
                fenced = not fenced
            elif not fenced and _HEADING.match(ln):
                heading, start = ln, i
            if not _UP.search(ln):
                continue
            before = "\n".join(lines[start : i + 1])
            why = next(
                (w for (f, h), w in _ALLOW.items() if f == name and heading.startswith(h)), ""
            )
            allowed = bool(why) and not (
                fenced and why.startswith("prose")
            )  # prose hides no command
            if not _POINTER.search(before) and not allowed:
                problems.append(f"{name}: {heading[:50]!r}: {ln.strip()[:60]}")
    return problems


def _runbook_texts() -> dict[str, str]:
    names = sorted(p.relative_to(_ROOT).as_posix() for p in _ROOT.glob("docs/runbooks/*.md"))
    names += sorted(p.relative_to(_ROOT).as_posix() for p in _ROOT.glob("infra/*.md"))
    return {n: _read(_ROOT / n) for n in names}


class TestComposeUpInventory:
    def test_the_real_files_have_no_unguarded_deploy_command(self) -> None:
        assert _compose_up_problems(_runbook_texts()) == []
        assert all(len(reason) > 10 for reason in _ALLOW.values())

    def test_the_caddy_runbook_step_3_carries_the_pointer(self) -> None:
        text = _read(_ROOT / "infra" / "CADDY-RUNBOOK.md")
        step = text[text.index("## STEP 3 ") : text.index("## STEP 4 ")]
        assert _POINTER.search(step.split("```", 1)[0])  # before the first command block

    @pytest.mark.parametrize(
        ("name", "old", "new"),
        [
            (
                "infra/CADDY-RUNBOOK.md",
                "do the STOP item of `docs/runbooks/deploy-fase1-minimumset.md` section 3.3 first",
                "go",
            ),
            (
                "docs/runbooks/deploy-fase1-minimumset.md",
                "**Any tree from 37-D(a) onward:** do the STOP item of section 3.3 of this "
                "runbook first",
                "**Note:** go",
            ),
        ],
    )
    def test_a_removed_pointer_is_found(self, name: str, old: str, new: str) -> None:
        texts = _runbook_texts()
        assert old in texts[name], old
        texts[name] = texts[name].replace(old, new)
        assert _compose_up_problems(texts) != []

    def test_a_new_unlisted_deploy_command_is_found(self) -> None:
        texts = _runbook_texts()
        for command in ("$DC up -d --build api", "$DC up api ui", "docker compose up"):
            texts["docs/runbooks/new-deploy.md"] = f"## 1. Deploy\n\n```bash\n{command}\n```\n"
            assert _compose_up_problems(texts) != [], command

    @pytest.mark.parametrize(
        ("name", "heading"),
        [
            ("infra/CADDY-RUNBOOK.md", "## STEP 2a"),
            ("infra/CADDY-RUNBOOK.md", "# Caddy Reverse Proxy"),
            ("docs/runbooks/api-key-auth-switch.md", "## 2. The hazard"),
            ("docs/runbooks/grafana-admin-password.md", "## 1. What changed"),
        ],
    )
    def test_a_fenced_deploy_command_in_a_prose_section_is_found(
        self, name: str, heading: str
    ) -> None:
        texts = _runbook_texts()
        text = texts[name]
        end = text.index("\n", text.index(heading)) + 1  # the allow-listed prose section
        plant = "\n```bash\ndocker compose up -d --build api ui caddy\n```\n"
        texts[name] = text[:end] + plant + text[end:]
        assert _compose_up_problems(texts) != []

    def test_deploy_3_8_has_only_the_rule_sentence_as_an_up_match(self) -> None:
        text = _runbook_texts()["docs/runbooks/deploy-fase1-minimumset.md"]
        s38 = text[text.index("### 3.8 ") : text.index("\n---\n", text.index("### 3.8 "))]
        assert [ln[:17] for ln in s38.splitlines() if _UP.search(ln)] == ["- **Setting it.**"]
