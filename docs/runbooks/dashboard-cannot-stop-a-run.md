# The dashboard cannot stop a run: operator fallback with keyed `curl` (CF-97-37)

**Audience:** the operator of the production stack (`/opt/trading-bot`), during a live incident.
**Source:** CF-97-37, risk findings RK-37B-02 and RK-37B-03, operator rule UI-1, pre-live item L-6. Linked from `api-key-auth-switch.md` (Part 2) and `deploy-fase1-minimumset.md` section 3.7.
**Status:** written for release R4 (37-D). It has **not** been run against a host when it was written; section 6 is the test that must pass on a **paper** run at every release gate.

After release R4 the API refuses every request without a key, and the browser reaches it only through the `ui` container. So when the `ui` container, Caddy's `/bff` path, the sign-in or the dashboard's own key fails, the dashboard cannot stop a run. This page is the way around it. It talks to the API through Caddy's `/api/*` block, which does not need the `ui` container.

## 1. The rule (UI-1) and when it applies

- Keep the fallback ready at all times: a host shell that reaches the server, the regular API key and the admin key stored **outside** the server and the ui container (for example a password manager), and this page.
- If the ui container is down, or the dashboard shows 401, 403, 502, 503 or 504, or **the Stop Run or emergency-stop button is missing**, do not wait. During a live incident, in this order:
  1. press the kill switch with the commands in 4.2 (it is exempt from rate limiting);
  2. stop the run (4.3, or 4.4 if the stop does not finish);
  3. manage open positions through the exchange's own interface. This page never replaces that.
  Then repair the ui.
- After a 504 on a stop, read the run's status (4.3) before you retry. The stop may already have run at the API.
- A viewer can watch but cannot act. Make sure an admin, or you with this page, can be reached. After any change to `ADMIN_EMAILS` or `VIEWER_EMAILS`, check that the badge shows `(admin)` and the emergency-stop button is visible.
- The kill switch only blocks new entries. It stops nothing and sells nothing: stopping a run is a separate action.

What the dashboard answers, and what it means:

| Answer | Cause | Do |
|---|---|---|
| 401 | session revoked, or an `ADMIN_EMAILS` typo; the whole dashboard is unusable, admin routes included | this page |
| 403 `forbidden` | you are signed in as a viewer (read-only) | sign in with an admin account, or this page |
| 502 `upstream_auth_failed` | the dashboard's `API_KEY` is wrong. The text says "the API is unreachable", but the API is up | this page; then fix the ui key (`api-key-auth-switch.md` section 3.3) |
| 503 `api_key_not_configured` | `API_KEY` is empty in the ui container; the admin routes also fail | this page |
| 504 `upstream_timeout` | the API took more than 70 s | read the run status (4.3) before any retry |
| no answer or a Caddy error | `ui` or Caddy is down | this page; if Caddy itself is down, see 2 |

## 2. What you need

- A shell on the server as the deploy user, and `curl` 7.55.0 or later (the commands use `-H @<(...)`).
- The API key and the admin key. Never `export` them, never put them in an argument, never run these steps under `set -x` or `bash -x`, never under `script` or any terminal recording.
- Caddy running. The API has no host port, so these commands reach it through Caddy: `https://<host>/api/v1/...`. If Caddy is down, check it with `docker ps -a --filter name=caddy --format '{{.Names}} {{.Status}}'` and start it with `docker start <name>` (the plain Docker CLI does not read the compose file, so it works even when compose will not load).
- The host name `<host>` of the substituted Caddyfile.

## 3. Shell setup (every new shell)

The keys are read from a prompt (`read -s`: not echoed, never in the shell history) or from the root-only `.env`. The `hdrs` helper is the one from `deploy-fase1-minimumset.md` (section 0, Conventions): it hands the keys to `curl` through a header file descriptor, never through an argument.

```bash
API_BASE='https://<host>/api/v1'
export DEPLOY_DIR=/opt/trading-bot
OUT=$(umask 077; mktemp)     # response bodies go here, mode 600, never to the screen
hdrs() {  # usage: curl ... -H @<(hdrs api admin)   (always inline; never store <(...) in a variable)
  local h
  for h in "$@"; do
    case $h in
      api)   [ -n "${API_KEY:-}" ]   && printf 'X-API-Key: %s\n'   "$API_KEY" ;;
      admin) [ -n "${ADMIN_KEY:-}" ] && printf 'X-Admin-Key: %s\n' "$ADMIN_KEY" ;;
    esac
  done
  return 0
}
# Each call empties "$OUT" first, gives up after 90 s, and prints ONLY the HTTP status code (`000` when nothing
# answered); the body is in "$OUT" (read it with jq as shown below).
call_api()   { local m=$1 p=$2; shift 2; : >"$OUT"; curl -q -s --max-time 90 -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs api) "$@" "$API_BASE$p"; }
call_admin() { local m=$1 p=$2; shift 2; : >"$OUT"; curl -q -s --max-time 90 -o "$OUT" -w '%{http_code}\n' -X "$m" -H @<(hdrs admin) "$@" "$API_BASE$p"; }
```

Then load the two keys. First remove any value of the same name that an earlier session may have exported (an exported key would reach curl's environment on every call), then take them from your password manager into the prompt:

```bash
unset API_KEY ADMIN_KEY
read -rs -p "X-API-Key: " API_KEY; echo
read -rs -p "X-Admin-Key: " ADMIN_KEY; echo
```

If you cannot reach the password manager, the host's `.env` holds the same two values (the admin key is `ADMIN_API_KEY`). Read them without printing them:

```bash
unset API_KEY ADMIN_KEY
API_KEY=$(grep -E '^API_KEY=' "$DEPLOY_DIR/.env" | tail -n1 | cut -d= -f2- | tr -d "\r\"'")
ADMIN_KEY=$(grep -E '^ADMIN_API_KEY=' "$DEPLOY_DIR/.env" | tail -n1 | cut -d= -f2- | tr -d "\r\"'")
```

Last step of every session: `unset API_KEY ADMIN_KEY; rm -f "$OUT"`.

## 4. The commands

Paths are the canonical ones, without a trailing slash. A trailing slash is answered with a redirect and counts in a different rate-limit bucket. Expect `200` unless stated otherwise. After each call, read the named fields from `"$OUT"` with `jq`: they hold no key.

**Read fields only after a `200`.** On `000`, a 5xx or a timeout the body is empty or may carry an error object: either way do not act on it. Re-run the status read (4.3) until it answers `200` before you decide anything. After any other non-200, read the error code (it is `detail.code`, or the text or list in `detail`; the filter prints one line for each of those shapes):

```bash
jq -r -c '.detail.code? // .detail' "$OUT"
```

### 4.1 Kill-switch status (read)

```bash
call_api GET /emergency/kill-switch
jq -r '.latched' "$OUT"
```

### 4.2 Press the kill switch (first step in an incident)

The reason is audited free text: write what is true, with no secrets and no personal data.

```bash
call_admin POST /emergency/kill-switch -H 'X-Emergency-Reason: dashboard cannot stop a run'
jq -r '.latched' "$OUT"
```

Expect `200` and `true`. It blocks new entries on every engine and stops nothing.

### 4.3 Stop one run (and read a run's status)

Find the run id (the dashboard, or this list of runs that are not finished, with their mode and strategy so that you pick the right one) and keep it in `RUN`. It must be a UUID in the dashed form:

```bash
call_api GET '/runs?include_archived=false&limit=500'
jq -r '.items[] | select(.status=="running" or .status=="resuming" or .status=="orphaned") | "\(.id) \(.status) \(.runMode) \(.config.strategy_name // "-")"' "$OUT"
RUN=PASTE-THE-RUN-ID-HERE
[[ $RUN =~ ^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$ ]] && echo RUN-OK || echo RUN-BAD
```

Only go on after `RUN-OK`. Stop it. For a live run the flatten decision is required: `true` sells every held symbol (never more than your own quantity), `false` leaves the position open and lists it. A paper run needs no decision (the default is `false`):

```bash
call_api DELETE "/runs/$RUN?flatten=true"
jq -r '.status, (.flatten.outcome // "-"), (.flatten.complete // "-")' "$OUT"
```

- `200` and `stopped`: done. Read `flatten.outcome` (`flattened` or `noop`) and `complete`.
- `409` with `flatten_incomplete`: the run is still running with its entries latched. Read what is left, then repeat once, then use 4.4. Stopping with `?flatten=false` leaves the position open: manage it at the exchange.
- `409` with `flatten_requires_running_engine`: the run is `orphaned` or `resuming`; use 4.4.
- `422` `flatten_decision_required`: a live run needs `?flatten=true` or `?flatten=false`.
- `404`: wrong id.

Read the status of a run (always after a `504` or a dropped connection, before any retry):

```bash
call_api GET "/runs/$RUN"
jq -r '.status' "$OUT"
```

### 4.4 Emergency stop (always stops the run)

Use it when 4.3 does not finish. It stops the run whatever the flatten outcome, and it is exempt from rate limiting.

```bash
call_api POST "/runs/$RUN/emergency-stop?flatten=true" -H 'X-Emergency-Reason: dashboard cannot stop a run'
jq -r '.status, (.flatten.outcome // "-"), (.unprotectedPositions | length), .exposureUnknown' "$OUT"
jq -r '.unprotectedPositions[] | "\(.symbol) \(.qty) \(.source)"' "$OUT"
```

Read the third value: more than `0` means positions are still held (or `exposureUnknown` is `true`); the second `jq` line lists them. Then manage them at the exchange as in 4.6, step 4: cancel the run's open orders and sell at most that quantity, never more than the free balance. Record it and escalate.

### 4.5 Clear the kill switch (only after the cause is known)

```bash
call_admin POST /emergency/kill-switch/clear -H 'Content-Type: application/json' -d '{"reason":"cause found and fixed; safe to resume"}'
jq -r '.wasLatched' "$OUT"
```

`409 kill_switch_active` blocks every new run while the switch is latched. A run's own `flatten_incomplete` latch is cleared separately.

### 4.6 No key works, or the API does not answer

If every call answers 401 or 403 although you hold the right keys, or the API gives `000` or 5xx for minutes, do not keep trying and do not roll the flip back (Part 2, section 9 of `api-key-auth-switch.md`: a rollback needs an api restart too, and it re-opens the API). In this order:

1. If any call still works, press the kill switch (4.2) first.
2. If any call still works, read and record the run's positions **before** you stop the api: the `unprotectedPositions` of the emergency stop (4.4), or the position list below (it is read from snapshots and can lag for a running run). Write the symbols and quantities in the deploy log; step 4 sells against that record.

```bash
call_api GET "/runs/$RUN/positions"
jq -r '.positions[] | "\(.symbol) \(.quantity)"' "$OUT"
```

3. Stop the api process. With compose: `$DC stop api` (`DC` is defined in `deploy-fase1-minimumset.md`, section 0). If compose will not load, use the plain Docker CLI: `docker ps --filter 'name=-api-1$' --format '{{.Names}}'` prints the container whose name ends in `-api-1`; then `docker stop` with that name. This stops every engine; live runs come back `orphaned` and are never resumed on their own (`cf2401-live-context.md` explains stop versus kill, and `$DC kill api` for a hung process).
4. Go to the exchange's own interface. Find the run's orders by the client-id prefix `<RUN>-` (the run id and a dash) and cancel them. **Sell at most the smaller of the recorded quantity (step 2) and the fills-derived quantity** (the run's own fills: buys minus sells); if you did not record a quantity in step 2, use the fills-derived one alone. A stop during a flatten can leave the ledger behind the exchange: this is why the fills-derived quantity can be smaller than the recorded one. **Never sell more than that quantity or the free balance, and never use "Max".** With the api down nothing enters and nothing exits on the bot's side, so positions and orders stay at the exchange unmanaged until you act. Record it and escalate.

### 4.7 Research while the kill switch is latched

While the kill switch is latched, the api refuses new research (backtests, optimisations, ML training and retraining) with `409` and code `kill_switch_active`. That is by design. Do not clear the switch to run research or to diagnose it (4.5 is only for after the cause is known); run research off the server.

A running optimisation stops at the next combination after a latch, and its request ends with `409` and code `aborted_kill_switch`: usually 10 to 25 s, and up to a minute or more for a heavy strategy on one long symbol (measured 75 s for `momentum_breakout`, 1 symbol, 50,000 bars). Nothing is saved; run it again after the clear. The dashboard waits up to 305 s for an optimisation launch, so it normally shows the stopped message itself; a client with a shorter limit may give up first and see a timeout instead. The log event `optimize.aborted_kill_switch` is the evidence either way. Backtests and ML jobs that were already running finish. A request above the server's size limit gets `422` and code `job_too_large` (deploy runbook, section 3.8).

## 5. What each status code means

| Status | Meaning |
|---|---|
| 200 | done; read the fields |
| 401 | the key is wrong, or was rotated: the admin key and the API key are different values; re-read both |
| 403 | the admin key is wrong (4.2 and 4.5 only; stop and emergency stop do not use it): re-read the admin key. A missing admin key gives 401, and a 429 cannot happen on 4.2 or 4.5 |
| 404 | wrong run id |
| 409 | the run is not in a state that allows this (read the code in `"$OUT"`) |
| 422 | a missing decision, for example `flatten` on a live run |
| 429 on 4.4 | the API key is wrong: the auth-failure limiter answers before the route, and the exemption does not cover it. Re-read the key from the password manager; a correct key passes at once |
| 429 on the stop (`DELETE`, 4.3) | the rate limit, or a wrong key: use 4.4 |
| 5xx or `000` | the API or Caddy is down. A `000` means no answer at all; check Caddy (2) and the API (`docker ps`) |

## 6. Test it at every release gate, on a paper run

This page is only worth anything if it works when you need it. Run it on a **paper** run (never a live one) at the R3 gate, the R4 gate and every deploy that touches the ui, Caddy or authentication (V-9737-11 extended; L-6):

0. **Precondition.** No live run is `running`, `resuming` or `orphaned` (read the picker of 4.3: no line with mode `live`). The drill presses the global kill switch, which latches every running engine, so with a live run present **skip the kill-switch steps** (4.2 and 4.5 in step 2) and record why in the deploy log. At R4 the D12 window guarantees there is none.
1. Start a paper run in the dashboard. Do one stop through the dashboard with your own admin account and check the badge shows `(admin)` and the emergency-stop button is visible.
2. Start a second paper run. Then, in order: 4.1 (`200`), 4.2 (`200`, `true`), 4.1 again (`true`), 4.5 (`200`), 4.1 once more (`false`).
3. Stop the second paper run with 4.3 (`200`, `stopped`). Read its status with the second command of 4.3: `stopped`.
4. Start a third paper run and stop it with 4.4 (`200`, `stopped`, `0` unprotected positions).
5. Record the status codes and the field values of every step, and the time from opening the shell to "run stopped" (the target is 5 minutes or less; longer is a finding, not a pass). No key may appear in the deploy log.
6. Prove that no key reached the history or the environment (each prints only a count; expected `0` on all three):

```bash
history | grep -c -F -f <(printf '%s\n' "$API_KEY")
history | grep -c -F -f <(printf '%s\n' "$ADMIN_KEY")
printenv API_KEY ADMIN_KEY | wc -l
```

7. `unset API_KEY ADMIN_KEY; rm -f "$OUT"`.

A step that does not give the expected result blocks the release.

## 7. Not verified when this was written

- None of these commands was run against a server. The status codes and field names come from the API source and the smoke runbook, not from a run.
- The error body shape (`detail.code`) was taken from the API source, not from a live answer; the filter also copes with a text or a list in `detail`.
- `-H @<(...)` needs bash and curl 7.55.0 or later; both are required by `deploy-fase1-minimumset.md` section 0.
- The history check assumes an interactive bash with history on.
