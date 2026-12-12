# API key auth switch (CF-97-37): Part 1, release R2 (wiring)

**Status:** historical. This Part 1 is the R2 procedure (wiring) and is kept for reference; its checks assume the pre-R4 defaults (`development`, auth off). The R4 flip is Part 2 (section 6 onward); where the two differ, Part 2 wins.
**Audience:** the operator of the production stack (`/opt/trading-bot`).
**Source:** `reports/vp2-cf9737/design-ruling.md` (DR-9737-02, DR-9737-14, DR-9737-17), `synthesis-37a-r1.md` sections 6 and 7.
**Scope of this part:** release R2 only. Part 2 (the flip, release R4) starts at section 6. Nothing in R2 changes who can call the API: `REQUIRE_API_AUTH` and `TRADING_ENVIRONMENT` keep their defaults.

## 1. What R2 changes

- `ui` gets `API_KEY` as a **required runtime variable** (compose `ui` environment). It is never a build argument and never `NEXT_PUBLIC_*`.
- `api` gets `API_KEY_HASH` as a **required** variable. It has no effect while auth is off, except that the shadow check from release R1 starts counting keyed requests.
- Caddy gets a `handle /bff/*` block with the same 1MB body cap as `/api/*`. It is inert: nothing calls `/bff` until release R3.
- `api` and `ui` get bounded Docker logs (`json-file`, 50m, 5 files). Reason: with `API_KEY_HASH` set and auth off, every keyless request (all dashboard polls until R3) logs one `auth.would_reject` WARNING, and compose set no log rotation before.

From this release the ui container receives `API_KEY`, and the four existing admin proxy routes (`/api/admin/kill-switch`, `kill-switch/clear`, `runs/[id]/resume`, `runs/[id]/entries-latch/clear`) start sending it as `X-API-Key` (an existing branch that was dead until now). With API auth still off the API ignores it; resume and entries-latch clear are counted by the 37-A shadow check, the kill-switch routes are admin-only and are not counted. Browser requests send no key until the BFF (R3) and are counted as `missing`; log rotation bounds the resulting WARNING lines.

R1 (patch 37-A, the shadow check) must be deployed first, so that the counter exists when the key starts to flow.

## 2. The hazard: the variables must be in `.env` before the new compose file arrives

Compose interpolates the whole file before it looks at any service. A missing or empty `API_KEY` or `API_KEY_HASH` makes **every** `$DC` command fail (`up`, `logs`, `ps`, `exec`, `stop`, also with one service selected). This was measured with Docker Compose v5.6.1 and dummy values (`reports/vp2-cf9737/verification-infra.md`). The error stops at the first missing variable, so fixing one can reveal the other.

Order, therefore: (1) pre-checks, (2) generate both variables in `.env`, (3) check them, (4) only then sync the new files, (5) `$DC config --quiet` and require exit code 0 **before any `down`, `up` or `stop`**, (6) deploy.

If compose refuses to load during an incident, the plain Docker CLI still works because it does not interpolate the compose file: `docker ps`, `docker logs <container>` (piped to `grep`) and `docker stop <container>`. Never use a general `docker inspect` of the api or ui container.

`docker run --env-file .env` (`Dockerfile.api:14`) is for development only, never with the production `.env`: it hands every value, including the raw `API_KEY`, to the container and bypasses the compose rename.

## 3. Steps

All commands run on the server as the deploy user. `DC`, `env_set` and `hdrs` are defined in `deploy-fase1-minimumset.md` section 0; redefine them in every new shell. Never `export` the key. Never run these steps under `set -x` (or `bash -x`): it prints every expanded value, including the key.

### 3.1 Pre-checks (counts only; any other value stops the deploy)

```bash
grep -c -E '^(TRADING_)?ENVIRONMENT=' "$DEPLOY_DIR/.env"                    # A1: total lines
grep -c -E '^(TRADING_)?ENVIRONMENT=development$' "$DEPLOY_DIR/.env"        # B1: must equal A1 (an empty value is not accepted)
grep -c -E '^REQUIRE_API_AUTH=' "$DEPLOY_DIR/.env"                          # A2: total lines
grep -c -E '^REQUIRE_API_AUTH=false$' "$DEPLOY_DIR/.env"                    # B2: must equal A2 (0 and 0, or 1 and 1)
test -e "$DEPLOY_DIR/.env.local"; echo "env_local=$?"                       # expected env_local=1 (absent)
printenv ENVIRONMENT TRADING_ENVIRONMENT REQUIRE_API_AUTH | wc -l           # deploying shell: expected 0
```

R2 changes no default, so a `.env` that already says `REQUIRE_API_AUTH=false` is normal (A2 and B2 both `1`). Any other value, including an empty one, makes A and B differ: stop and report it.

If compose runs from a systemd unit, also check `systemctl show <unit> -p Environment | grep -c ENVIRONMENT` (expected `0`). Compose takes the shell environment over `.env`, so the `printenv` line is not optional.

### 3.2 Generate the key and its hash (stdin only)

The key comes from 32 random bytes, goes straight into a helper through stdin, is never echoed and never in an argument list or shell history. The hash is computed inside the helper from the same stream. The key is independent of `ADMIN_API_KEY`.

```bash
env_set_key_pair() {  # usage: openssl rand -hex 32 | env_set_key_pair   (reads ONE line; needs 64 hex characters)
  local key
  IFS= read -r key && [ "${#key}" -ge 64 ] || { echo "STOP: need at least 32 random bytes (64 hex characters) on stdin"; return 1; }
  printf '%s\n' "$key" | env_set API_KEY \
    && printf '%s' "$key" | sha256sum | cut -d' ' -f1 | env_set API_KEY_HASH
}
openssl rand -hex 32 | env_set_key_pair
```

`env_set` stops on a duplicate line or a wrong mode; follow its `STOP:` line. Do not type or paste a key into a shell. To rotate later, see Part 2.

### 3.3 Check the pair (prints only OK or MISMATCH)

```bash
key_pair_check() {
  local k h a
  k=$(grep -E '^API_KEY=' "$DEPLOY_DIR/.env" | tail -n1 | cut -d= -f2- | tr -d "\r\"'")
  h=$(grep -E '^API_KEY_HASH=' "$DEPLOY_DIR/.env" | tail -n1 | cut -d= -f2- | tr -d "\r\"'")
  a=$(grep -E '^ADMIN_API_KEY=' "$DEPLOY_DIR/.env" | tail -n1 | cut -d= -f2- | tr -d "\r\"'")
  [ -n "$k" ] && [ "$k" != "$a" ] && [ "$(printf '%s' "$k" | sha256sum | cut -d' ' -f1)" = "$h" ] && echo OK || echo MISMATCH
}
key_pair_check
```

`OK` means the hash matches the key and the key differs from the admin key. `MISMATCH` covers every failure: run 3.2 again. Then count the lines (each must print `1`):

```bash
grep -c -E '^API_KEY=.+' "$DEPLOY_DIR/.env"
grep -c -E '^API_KEY_HASH=.+' "$DEPLOY_DIR/.env"
```

### 3.4 Sync the files, validate, deploy (D12 window: no live positions)

1. Sync the tree as in `deploy-fase1-minimumset.md` section 3.4, then re-substitute the Caddyfile hostname (`infra/caddy-config.sh`).
2. `$DC config --quiet; echo "exit=$?"` must print `exit=0` and nothing else. After each fix run it again.
3. `$DC up -d --build api ui` recreates the api and ui containers: it is an API restart, which orphans live runs (`recover_orphaned_runs`). With no live positions this is the accepted D12 case.
4. Caddy: follow `caddy-metrics-block.md` section 2 (validate, reload, then the live check, with the stale bind-mount fallback). The syntax of the new block was **not** run against Caddy when this was written (no `caddy` binary was available); `caddy validate` before the reload is the check.

### 3.5 Checks after the deploy

```bash
docker inspect --format '{{.HostConfig.LogConfig.Type}} {{json .HostConfig.LogConfig.Config}}' "$($DC ps -q api)"
docker inspect --format '{{.HostConfig.LogConfig.Type}} {{json .HostConfig.LogConfig.Config}}' "$($DC ps -q ui)"
```

Expected for both: `json-file` with `max-file` `5` and `max-size` `50m`. Both commands print the log settings only.

The `/bff/*` block with its body cap is in force (counts only, run through the caddy container). **Unverified when this was written:** no `caddy` binary was available, so the exact JSON strings could not be checked; the first host run records them under V-9737-05.

```bash
$DC exec -T caddy caddy adapt --config /etc/caddy/Caddyfile --adapter caddyfile | grep -o '"/bff/\*"' | wc -l          # expected: at least 1
$DC exec -T caddy caddy adapt --config /etc/caddy/Caddyfile --adapter caddyfile | grep -o '"max_size":1000000' | wc -l   # expected: 4 (auth, admin, api, bff)
```

A different count is a stop: report it, do not reinterpret it. No HTTP probe replaces this check: the UI's sign-in middleware covers `/bff/*` and answers an unauthenticated request with a redirect before the body is read, so a 413, a 502 or a 307 would not tell whether the block is in force.

The value compose resolves for the api's `ENVIRONMENT` (V-9737-10, at every release). Keep the filter inline: the full rendering contains secrets and is never printed.

```bash
$DC config --format json | jq -r '.services.api.environment.ENVIRONMENT'      # expected: development
```

The ui container holds the same key as `.env`. Only `OK` or `MISMATCH` is printed; the single quotes keep `$API_KEY` unexpanded on the host, and the expected hash goes through the pipe (stdin), never an argument. `sha256sum` in the ui image is BusyBox (alpine); that is unverified here and the first host run confirms it.

```bash
grep '^API_KEY_HASH=' "$DEPLOY_DIR/.env" | cut -d= -f2- \
  | $DC exec -T ui sh -c 'read h; [ "$(printf %s "$API_KEY" | sha256sum | cut -d" " -f1)" = "$h" ] && echo OK || echo MISMATCH'
```

Expected `OK`.

Prove the key pair at the API with one keyed request, then read the counter (Prometheus scrapes every 15 s, so wait about 30 s):

```bash
API_KEY=$(grep -E '^API_KEY=' "$DEPLOY_DIR/.env" | tail -n1 | cut -d= -f2- | tr -d "\r\"'")
curl -q -s -o /dev/null -w '%{http_code}\n' -H @<(hdrs api) https://<host>/api/v1/runs
unset API_KEY
curl -s 'http://127.0.0.1:9090/api/v1/query?query=api_auth_shadow_total'
$DC logs --since 10m api 2>&1 | grep -c -E '"reason": ?"reject"'
```

Expected: the curl prints `200` (auth is off); `api_auth_shadow_total{result="ok"}` is above 0 and `{result="reject"}` is 0; the last command prints `0`. A `reject` above 0 means `API_KEY` and `API_KEY_HASH` do not match: stop and run 3.2 and 3.3 again. `{result="missing"}` is expected to rise during R2 (the dashboard still sends no key); it is not a failure until R3.

**What this gate proves, and what it does not.** It proves: (1) the `.env` pair is consistent (3.3); (2) the api process holds the matching hash (a keyed request raises `ok`, `reject` stays 0); (3) the ui container holds the same key (the container check prints `OK`); (4) log rotation is active on `api` and `ui`. It does **not** prove that every UI path attaches the key. That is the R3 gate (V-9737-12).

## 4. Rollback

Revert only the two `:?` lines in `infra/docker-compose.yml`: delete the `ui` `API_KEY` line, and set the `api` line back to `API_KEY_HASH: ${API_KEY_HASH:-}`. Keep the `logging:` blocks and the `/bff/*` Caddy block (the block is inert). Then `$DC up -d api ui`.

`API_KEY_HASH` may stay in `.env`: with auth off it only feeds the shadow check, and its WARNING lines stay bounded because the log rotation stays active. `API_KEY` may stay too; nothing reads it after the revert. Do not revert the whole patch: that would bring back unbounded logs while `API_KEY_HASH` is still set. If compose refuses to load, use the plain Docker CLI commands in section 2.

## 5. Not verified when this was written

- The Caddyfile syntax and the behaviour of the `/bff/*` block, and the exact strings of the `caddy adapt` count check (no `caddy` binary; static text pins only; the first host run records the strings under V-9737-05).
- `sha256sum` and `sh` inside the ui image for the container-side key check (BusyBox in an alpine image is assumed). The shell logic of that check was run outside a container against a scratch file.
- The `docker inspect --format` output on the production Docker version and the log rotation behaviour on the host (compose syntax was validated with Docker Compose v5.6.1 `config` only).
- The helpers in 3.2 and 3.3 were run only against a scratch file with dummy values, never against a real `.env`.

---

# API key auth switch (CF-97-37): Part 2, release R4 (the flip)

**Audience:** the operator of the production stack (`/opt/trading-bot`).
**Source:** CF-97-37 37-D, risk findings RK-37B-02 and RK-37B-03, operator rule UI-1, pre-live item L-6.
**Scope of this part:** release R4 only. R0 to R3 are deployed (`deploy-fase1-minimumset.md`, section 3.7, lists the releases). The R4 defaults apply to any deploy of a tree from 37-D(a) onward: the STOP item in `deploy-fase1-minimumset.md`, section 3.3, comes first. **Nothing in this part is deployed by merging the patch that contains it.** The flip happens when you run section 8 on the server, and only after every row of section 7 holds.

## 6. What R4 changes (read first)

- `infra/docker-compose.yml`: the api gets `REQUIRE_API_AUTH` default `true` (was `false`) and `ENVIRONMENT` from `TRADING_ENVIRONMENT` with default `production` (was `development`). Nothing else changes in compose: `API_KEY:?` on the ui and `API_KEY_HASH:?` on the api stay.
- At start the api now checks `_validate_production_posture` (`apps/api/config.py`). It **refuses to start**, with one fixed-text line that names the failed rule and never a value, unless: auth is on; `API_KEY_HASH` is set and is not on the weak-key denylist; `ADMIN_API_KEY` differs from the API key; rate limiting is on; debug is off. Compose does not pass `DEBUG` or `RATE_LIMIT_ENABLED`, so a `.env` line for them cannot trip it.
- In production the api ignores `?api_key=` (header only) and serves no API docs pages.
- `infra/Dockerfile.ui`: the Node image is pinned to an exact tag (`20.20.2`, Alpine `3.23`). undici 7.30.2 needs Node 20.18.1 or later. The ui image is rebuilt in the flip.
- `.env.example` now shows `REQUIRE_API_AUTH=true` and the development override as commented lines.

Operator-visible behaviour change, to announce before the deploy:

- Every `/api/v1/*` request needs the key (401 without it), except `/api/v1/metrics` (also answered 404 by Caddy); `/health` and `/metrics` stay open. Send the key as `X-API-Key`. The admin routes need `X-Admin-Key` (401 without it, 403 with a wrong one): the two kill-switch routes need it instead of `X-API-Key`; resume and entries-latch/clear need both. A path that matches no route answers 404. Any script, bookmark or tool on a tailnet device that used the API without a key now gets `401`. The dashboard is unaffected: its server code sends the key.
- `/health` and `/metrics` stay open because the container healthchecks and Prometheus need no key.
- The operator fallback is `dashboard-cannot-stop-a-run.md`. Keep both keys outside the server.
- The api restart orphans live runs: D12, deploy only with no live positions.

**Local development.** An open API is still possible for development only, and only on purpose: set **both** `TRADING_ENVIRONMENT=development` and `REQUIRE_API_AUTH=false` in the `.env` of that machine (`.env.example` explains it). There is no compose-level development default. With only `REQUIRE_API_AUTH=false` the api refuses to start; with only `TRADING_ENVIRONMENT=development` auth stays on. `TRADING_ENVIRONMENT=test` together with `REQUIRE_API_AUTH=false` also starts the api open, because only `production` is validated. Never keep any of these lines on a server after the flip (the STOP item in `deploy-fase1-minimumset.md`, section 3.3, writes `development` and `false` there before it, and 8.3 replaces them).

`docker run --env-file` with the production `.env` stays forbidden; the comment block at the top of `infra/Dockerfile.api` says why (it hands the container every secret and bypasses the compose mapping, so the api could start open).

## 7. Preconditions (every row must hold; any "no" stops the flip)

| # | Precondition | How you know |
|---|---|---|
| 1 | **D12:** no live positions and no live run running, resuming or orphaned | `deploy-fase1-minimumset.md`, sections 3.1 and 4.1a; the api restart orphans live runs |
| 2 | R3 is deployed and its gate passed (V-9737-03, V-9737-05, V-9737-16, V-9737-11 extended, the stop-under-load measurement) | the R3 deploy log |
| 3 | **V-9737-12:** the shadow gate G1 to G3 | 7.1 below |
| 4 | **V-9737-07:** the exit-config preflight of `deploy-fase1-minimumset.md`, section 3.6, (`--entrypoint python`, no migration entrypoint) still exits `0` under the new defaults | run it with the new `.env` values staged (8.3); record the exit code |
| 5 | The operator holds the API key and the admin key outside the server, and has the fallback page | you can open the password manager entry and `dashboard-cannot-stop-a-run.md` |
| 6 | The fallback test (`dashboard-cannot-stop-a-run.md`, section 6) passed on a paper run in the deploy that is current on the host (L-6) | the deploy log |
| 7 | `key_pair_check` (Part 1 of this document, section 3.3) prints `OK` | the hash is the key's SHA-256 and the key differs from `ADMIN_API_KEY` |
| 8 | The api restart window is announced (D12) and no live exit is pending | 8.1 |

### 7.1 V-9737-12: the shadow gate (G1 to G3)

While auth is off the api counts what auth would decide, with one label only (`result`: `ok`, `reject`, `missing`), and it logs every non-`ok` result as `auth.would_reject` with `reason`, `path` and `method`. The counter cannot show a route class, so the gate has three conditions. All of them hold at the flip decision, after R3 is deployed.

**The gate commands must not pass by accident.** Each block below runs in its own subshell with `set -eo pipefail` and checks that `DC` is set. **Empty output or any error is a FAIL**, never a pass: a missing variable, a down Prometheus or an empty log would otherwise print `0` and look like success.

**Keyless probes break the window.** Do not run the keyless probes inside the 24 h window: `infra/caddy-validate.sh` (test 2), `infra/CADDY-RUNBOOK.md` STEP 5, and `deploy-fase1-minimumset.md`, section 5.1, which refers to them, all call `/api/v1/health/background` without a key. Each one counts as `missing` and logs `auth.would_reject`, and **a run restarts the window**.

**G1, 24 h counter window.** Prometheus scraped the api without a gap for at least 24 h: the minimum of `up` is `1` and the number of samples is at least **5703** (99% of the 5760 samples that the 15 s `scrape_interval` of `infra/prometheus.yml` gives in 24 h). Both counters did not rise (both values are `0`; `increase()` handles restarts):

```bash
( set -eo pipefail
q() { local v; v=$(curl -s -G 'http://127.0.0.1:9090/api/v1/query' --data-urlencode "query=$1" | jq -r '.data.result[].value[1]') && [ -n "$v" ] || { echo "FAIL: no answer for $1"; return 1; }; echo "$v"; }
q 'min_over_time(up{job="trading-bot-api"}[24h])'
q 'count_over_time(up{job="trading-bot-api"}[24h])'
q 'increase(api_auth_shadow_total{result="reject"}[24h])'
q 'increase(api_auth_shadow_total{result="missing"}[24h])' )
```

**G2, one dashboard session.** Read the three series, use every route class of the dashboard once (runs list and detail, a stop on a **paper** run, the kill-switch status read only, optimize, models), wait about 30 s for the scrape, and read them again. `ok` rose; `reject` and `missing` are **unchanged**:

```bash
curl -s 'http://127.0.0.1:9090/api/v1/query?query=api_auth_shadow_total' | jq -r '.data.result[] | "\(.metric.result) \(.value[1])"'
```

**G3, 24 h log window.** First the retention check: the oldest line must be at least 24 h old (the first line shows the current time and the timestamp of the oldest line read; if that timestamp is younger than 24 h, wait). `oldest line read: unknown` counts as FAIL: the read does not prove that the log covers the period being checked. Then the count, which must be `0`; any line is listed grouped by path, method and reason (no key value is ever logged):

```bash
( set -eo pipefail; : "${DC:?DC is not set}"
first=$($DC logs --timestamps api | sed -n 1p) || { echo "FAIL: logs read failed"; exit 1; }; [ -n "$first" ] || { echo "FAIL: no log"; exit 1; }
ts=$(printf '%s\n' "$first" | awk 'match($0, /[0-9]+-[0-9]+-[0-9]+T[0-9:.]+Z/) {print substr($0, RSTART, RLENGTH)}'); echo "now $(date -u +%FT%TZ); oldest line read: ${ts:-unknown}"
out=$($DC logs --since 24h api) || { echo "FAIL: logs read failed"; exit 1; }; [ -n "$out" ] || { echo "FAIL: no log lines in 24 h"; exit 1; }
printf '%s\n' "$out" | grep -c 'auth.would_reject' || true
printf '%s\n' "$out" | grep 'auth.would_reject' | sed 's/^[^{]*//' | jq -r '"\(.path) \(.method) \(.reason)"' | sort | uniq -c || true )
```

For each client in that list, give it the key or retire it, and then **restart the 24 h window**: an old pass does not count. Any rise of `missing` or `reject` in G1 or G2 means a dashboard path sends no key or a wrong one: stop, find the path, do not flip.

## 8. The flip

All commands run on the server as the deploy user. `DC`, `env_set` and `hdrs` are defined in `deploy-fase1-minimumset.md`, section 0 (Conventions); `key_pair_check` is defined in Part 1 of this document, section 3.3; `call_api` is defined in `dashboard-cannot-stop-a-run.md`, section 3. Redefine them in every new shell. Never `export` a key, never run these steps under `set -x`, never record the session.

### 8.1 Announce and re-check (D12)

Announce the window. Re-check, immediately before 8.4, that no live run is running, resuming or orphaned and no live position is open (`deploy-fase1-minimumset.md`, section 4.1a). A live position stops the flip. Then record the state before the flip (load the helpers and the keys from `dashboard-cannot-stop-a-run.md`, section 3): the runs that are not finished, and the kill switch (a latch persists across the restart):

```bash
call_api GET '/runs?include_archived=false&limit=500'
jq -r '.items[] | select(.status=="running" or .status=="resuming" or .status=="orphaned") | "\(.id) \(.status) \(.runMode) \(.config.strategy_name // "-")"' "$OUT"
call_api GET /emergency/kill-switch
jq -r '.latched' "$OUT"
```

### 8.2 Keep the way back

Tag the images that run now, so that the ui rollback does not depend on a rebuild. Replace `R3COMMIT` with the short commit currently deployed (7 to 12 hex characters):

```bash
R3COMMIT=REPLACE_ME
[[ "$R3COMMIT" =~ ^[0-9a-f]{7,12}$ ]] && docker tag crypto-trading-bot/ui:local "crypto-trading-bot/ui:r3-$R3COMMIT" && docker tag crypto-trading-bot/api:local "crypto-trading-bot/api:r3-$R3COMMIT" && echo tagged || echo "STOP: set R3COMMIT"
```

Continue only after `tagged`. Note both tags in the deploy log: rollback (9.3) reads the tag from there.

### 8.3 Set the two values explicitly and validate (the old stack is still running)

Counts only; each expected value is in the comment. Any other value is a stop: report it.

```bash
grep -c '^TRADING_ENVIRONMENT=' "$DEPLOY_DIR/.env"                          # expected 1 (the STOP item wrote it)
grep -c '^REQUIRE_API_AUTH=' "$DEPLOY_DIR/.env"                             # expected 1 (the STOP item wrote it)
test -e "$DEPLOY_DIR/.env.local"; echo "env_local=$?"                       # expected env_local=1 (absent)
printenv ENVIRONMENT TRADING_ENVIRONMENT REQUIRE_API_AUTH | wc -l           # deploying shell: expected 0
```

Write both values on purpose, so the host does not depend on a default (the value arrives on stdin):

```bash
printf '%s\n' production | env_set TRADING_ENVIRONMENT
printf '%s\n' true | env_set REQUIRE_API_AUTH
```

Then sync the files as in `deploy-fase1-minimumset.md`, section 3.4, and re-substitute the Caddyfile hostname. Validate (nothing may be restarted before both print what is expected):

```bash
$DC config --quiet; echo "exit=$?"                                                       # expected: exit=0 and nothing else
$DC config --format json | jq -r '.services.api.environment.ENVIRONMENT'                  # expected: production
$DC config --format json | jq -r '.services.api.environment.REQUIRE_API_AUTH'              # expected: true
```

Both values must be exactly as written: `test` or `development` here means the api would start open or refuse to start. Keep the filters inline: the full rendering contains secrets and is never printed. `ENABLE_LIVE_TRADING` is not touched by R4: it stays `false` or unset in `.env` (the checklist in `deploy-fase1-minimumset.md`, section 3.3) unless a live window is open on purpose. Run the preflight of `deploy-fase1-minimumset.md`, section 3.6, now (V-9737-07) and record its exit code.

### 8.4 Deploy (an api restart: D12)

```bash
$DC up -d --build api ui
```

Wait until both are healthy, then:

```bash
$DC ps --format '{{.Service}} {{.Health}}'                  # api and ui: healthy
$DC exec -T ui node --version                              # a version of 20.18.1 or later (V-9737-16); the pinned image prints v20.20.2
docker buildx imagetools inspect node:20.20.2-alpine3.23 | grep -m1 '^Digest:'   # record this line in the deploy log (the digest of the base image)
```

The `Digest:` line is the base image's multi-arch digest at deploy time. Pinning it in `infra/Dockerfile.ui` is CF-97-71, not part of R4; the recorded line is the evidence of what was built.

### 8.5 Checks after the flip (all must hold)

```bash
( set -eo pipefail; : "${DC:?DC is not set}"
out=$($DC logs --since 10m api 2>&1) || { echo "FAIL: logs read failed"; exit 1; }
printf '%s\n' "$out" | grep -c 'environment=production refused' || true    # expected 0 (a count above 0: the api refused to start; read the rule it names)
printf '%s\n' "$out" | grep -c 'api.auth_disabled' || true )              # expected 0
curl -s -o /dev/null -w '%{http_code}\n' https://<host>/api/v1/runs        # no key: expected 401
unset API_KEY ADMIN_KEY
API_KEY=$(grep -E '^API_KEY=' "$DEPLOY_DIR/.env" | tail -n1 | cut -d= -f2- | tr -d "\r\"'")
curl -q -s -o /dev/null -w '%{http_code}\n' -H @<(hdrs api) https://<host>/api/v1/runs   # with the key: expected 200
```

Then list the runs and read the kill switch again, as in 8.1 (with the helpers of `dashboard-cannot-stop-a-run.md`, section 3, and the key loaded above). Paper runs that were `running` before the flip are `running` again, none is unexpectedly `orphaned`, and the kill-switch status is what it was before:

```bash
call_api GET '/runs?include_archived=false&limit=500'
jq -r '.items[] | select(.status=="running" or .status=="resuming" or .status=="orphaned") | "\(.id) \(.status) \(.runMode) \(.config.strategy_name // "-")"' "$OUT"
call_api GET /emergency/kill-switch
jq -r '.latched' "$OUT"
unset API_KEY ADMIN_KEY; rm -f "$OUT"
```

Then in a browser, signed in as an admin: the pages load with data (the dashboard's server code sends the key), the badge shows `(admin)`, the emergency-stop button is visible, and Prometheus shows the target `trading-bot-api` as `UP` (`/metrics` needs no key).

Then run the fallback test on a paper run: `dashboard-cannot-stop-a-run.md`, section 6, including the stop through the dashboard with your own admin account and the kill-switch press and clear. **The flip is not finished until that test passed.** Record the results in the deploy log; no key may appear in it.

A failed check: roll back (Part 2, section 9, of this document) unless the cause is a single named rule from the api's start-up line that you can fix in `.env` in minutes, with no live run affected.

### 8.6 Post-flip watch (7 days)

For 7 days after the flip, once a day, count the `401` answers the api gave in the last 24 h, grouped by path and method. Each one is logged as `auth.missing_key` or `auth.invalid_key` with its `path` and `method`; no key value is ever logged. A failed or empty log read is a `FAIL`, as in 7.1. `oldest line read: unknown` counts as FAIL: the read does not prove that the log covers the period being checked. In a clean read the first line printed is the current time and the timestamp of the oldest line the read covered, and a clean day then prints `0` before the (then empty) grouped list:

```bash
( set -eo pipefail; : "${DC:?DC is not set}"
out=$($DC logs --timestamps --since 24h api) || { echo "FAIL: logs read failed"; exit 1; }; [ -n "$out" ] || { echo "FAIL: no log lines in 24 h"; exit 1; }
ts=$(printf '%s\n' "$out" | sed -n 1p | awk 'match($0, /[0-9]+-[0-9]+-[0-9]+T[0-9:.]+Z/) {print substr($0, RSTART, RLENGTH)}'); echo "now $(date -u +%FT%TZ); oldest line read: ${ts:-unknown}"
printf '%s\n' "$out" | grep -cE 'auth\.(missing|invalid)_key' || true
printf '%s\n' "$out" | grep -E 'auth\.(missing|invalid)_key' | sed 's/^[^{]*//' | jq -R -r 'fromjson? | "\(.path) \(.method)"' | sort | uniq -c || true )
```

Each unexpected client in that list (a script, a cron job or a device that never got the key) is resolved by giving it the key or retiring it. The gate in 7.1 only sees clients that called inside its window; this watch catches the rest. `$DC logs` covers only the current container, so an api recreate (a key rotation in section 10, a redeploy) discards the earlier lines: if the first timestamp printed is younger than 24 h, part of that day was not read. After an api recreate, extend the watch by a day.

## 9. Rollback, and what it means after the flip

Rolling the flip back **re-opens the API**: every device that can reach it can call it again without a key. It also turns back on what `development` enables: the API docs pages and the `?api_key=` query parameter (keys in URLs end up in proxy logs). Do it only on purpose, and record why.

**During a live incident do not roll back to regain control.** A rollback needs an api restart too, and the restart stops every engine, so it does not help you stop trading and it opens the API. Use `dashboard-cannot-stop-a-run.md` (section 4.6 covers the case that no key works). Rollback is for a failed flip inside the D12 deploy window, when no live run exists.

1. Write the old values explicitly (this is an api restart: D12 applies again, and a live position must not exist):

```bash
printf '%s\n' development | env_set TRADING_ENVIRONMENT
printf '%s\n' false | env_set REQUIRE_API_AUTH
$DC config --quiet; echo "exit=$?"                                                       # expected: exit=0 and nothing else
$DC up -d api ui
```

2. No code is reverted. The ui keeps sending its key; the api ignores it while auth is off, and the shadow counter starts counting again. Clients that already use the key keep working; clients that never needed one work again. The keys stay valid, so do not delete them.
3. To go back to the old ui image only (for example the Node pin misbehaves, while the API stays closed): take the tag `r3-...` from the deploy log, or list the images with `docker images 'crypto-trading-bot/ui'` (never from a shell variable: a new shell has none), then `docker tag crypto-trading-bot/ui:r3-REPLACE_ME crypto-trading-bot/ui:local` with that value in place of `REPLACE_ME`, then `$DC up -d ui`. This does not touch the auth setting.
4. If the api refuses to start, read the rule it names (`$DC logs --since 10m api 2>&1 | grep 'environment=production refused'`). Fix that value in `.env` and run `$DC up -d api`. Opening the API is the last resort, not the first.
5. If compose refuses to load during an incident, the plain Docker CLI still works because it does not interpolate the compose file (Part 1 of this document, section 2): `docker ps`, `docker logs <container>` and `docker stop <container>`.

Record the rollback and the reason in the deploy log, and tell the user: after it, any tailnet device can call the API again.

## 10. Rotating the key later

Generate the pair again with the helper of Part 1 of this document (section 3.2; it replaces both lines), check it with `key_pair_check` (Part 1, section 3.3), then `$DC up -d api ui` in one command (an api restart: D12), and run the checks in 8.5. The `ui` and the `api` must restart together, because there is a moment in which the old key and the new hash disagree. Store the new key outside the server, replace the old entry, and remove the old one. A zero-downtime rotation with `API_KEY_HASH_SECONDARY` exists in the API settings, but compose does not pass that variable, so it is not available here.

## 11. Not verified when this was written

- None of Part 2 was run on a host. Compose was rendered with Docker Compose `config` and run-time dummy values only (production defaults, a missing key, the development override); no container was started, no image was built, and there is no `caddy` binary or Docker daemon in the authoring environment.
- The Node image tag and Alpine suffix were read from Docker Hub's tag list. The digest is recorded at deploy (8.4) and is not pinned in the Dockerfile (CF-97-71).
- The wording of V-9737-07 and V-9737-12 was rebuilt from the state notes and the review reports; the original design document was lost with the container (a reviewer should confirm the rows in Part 2, section 7, of this document).
- `docker compose ps --format` and `exec ui node --version` output on the production Docker version, and `jq` on the Prometheus answer, were not run.
