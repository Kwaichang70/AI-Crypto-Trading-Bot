# Release R3 and R4: operator briefing

One page of facts and links for the operator who deploys R3 and later runs the R4 flip. It holds no procedure and no command: every step is in the runbook it links. If this page and a runbook differ, the runbook is right; tell the maintainers.

## 1. R3

- **Target:** deploy `e62f5ae`, the last commit before 37-D(a) (`deploy-fase1-minimumset.md`, section 3.7, R3 row). Record the R3 diff listed there in the deploy log.
- **Any later tree:** do the STOP item of `deploy-fase1-minimumset.md`, section 3.3, first. The compose defaults changed with 37-D(a) (production, auth on), so both `.env` lines must be written explicitly before any sync of such a tree.
- **What R3 changes for you:**
  - the dashboard calls the API only through its BFF (`deploy-fase1-minimumset.md`, section 3.7);
  - a viewer account is read-only and sees "Your account is read-only (viewer)" (`apps/ui/src/lib/api.ts`);
  - rate-limit buckets follow the matched route, so the stop-run route has a bucket of its own (`apps/api/rate_limit.py`);
  - the sign-in check covers every path except the listed ones, and an image-looking path no longer skips it (`apps/ui/src/middleware.ts`);
  - the admin routes check the session and role before anything about the request (`apps/ui/src/app/api/admin/runs/[id]/resume/route.ts`).

## 2. What arrives only with R4 or later trees

- **The API key is required.** Every `/api/v1/*` request needs the key (401 without it), except `/api/v1/metrics` (also answered 404 by Caddy); `/health` and `/metrics` stay open. The admin routes need `X-Admin-Key` (401 without it, 403 with a wrong one): the two kill-switch routes need it instead of `X-API-Key`; resume and entries-latch/clear need both. A path that matches no route answers 404. So any script or tool that used the API without a key breaks (`api-key-auth-switch.md`, Part 2, section 6). The api refuses to start unless the production posture holds.
- **Research is refused while the kill switch is latched:** backtests, optimisations and ML training get `409` `kill_switch_active`, by design. Do not clear the switch to run or diagnose research; run it off the server (`dashboard-cannot-stop-a-run.md`, section 4.7).
- **Requests above the size limit get `422` `job_too_large`.** The limit is 50,000 bar-symbols (range 1 to 100,000). Compose forwards `JOB_MAX_BAR_SYMBOLS` from `.env` with default 50,000. The api accepts 1 to 100,000, the CF-26-84 T2 upper bound; a value outside that range makes it refuse to start. Record a value above 50,000 in the deploy log. While a live run exists the api caps research at 50,000 automatically, and a live create or promote can be refused (409, try again after a few seconds) while a larger research job finishes its current step. Write a plain whole number, with no `$` and no quotes; a `${NAME}` value would copy another variable into the api. See `deploy-fase1-minimumset.md`, section 3.8.
- **A raised limit next to a live run:** with the limit above 50,000 a live create or promote can be refused (409 `research_job_running`, try again after a few seconds) while a large research job finishes its current step, about 90 seconds of computation on our test machine (longer on a slower server or while price history is downloaded); after a refusal, research above 50,000 stays refused for 120 seconds; resume, stop, emergency stop and the kill switch are never refused because of research or this limit (`deploy-fase1-minimumset.md`, section 3.8).
- **What `.env` can set:** A `.env` line reaches the api container only if the api `environment:` block in `infra/docker-compose.yml` references it as `${NAME}`. The container sees the block's key, which can differ from the `.env` name (for example `TRADING_ENVIRONMENT` in `.env` becomes `ENVIRONMENT` in the container). A `.env` line that no entry references has no effect on the api.
- **A running optimisation stops at the next combination after a latch with `409` `aborted_kill_switch`:** usually 10 to 25 s, up to a minute or more for a heavy strategy (75 s measured). Nothing is saved. The dashboard waits 305 s for a launch, so it normally shows the message. The log event `optimize.aborted_kill_switch` is the evidence. Backtests and ML jobs already running finish.
- **The dashboard says** (`apps/ui/src/lib/api-refusals.ts`):
  - "The kill switch is on: backtests, optimizations and model training are refused while it is on.";
  - "This request is too large: the server accepts at most N bar-symbols (bars × symbols). Reduce the date range or the number of symbols.";
  - "The optimization was stopped because the kill switch was turned on. Nothing was saved. Run it again after the kill switch is cleared."

## 3. The flip

- **D12:** deploy only with no live positions; the api restart orphans live runs (they are not resumed automatically).
- **The R4 flip has its own preconditions:** `docs/runbooks/api-key-auth-switch.md` Part 2 section 7 (V-9737-07, and the V-9737-12 gate G1–G3). Do not start the flip from this page.
- **The gate** G1 to G3 is in `api-key-auth-switch.md`, section 7.1. **Empty output or any error is a FAIL**, never a pass.
- **Keyless probes stay outside the 24 h window;** a run restarts it (section 7.1).
- **The fallback helpers pass `-q` first,** so they ignore `~/.curlrc` (`dashboard-cannot-stop-a-run.md`, section 3).
- **The 7-day watch** is section 8.6. Its output is the current time and the timestamp of the oldest log line it read, then a count, then the grouped list. A count of `0` is a clean day; a `FAIL` line is a failed read, not a clean day; a first timestamp younger than 24 h means part of the day was not read. After an api recreate, extend the watch by a day.
- **Record the Node image digest at deploy** (`api-key-auth-switch.md`, section 8.4).
- **Rollback re-opens the API.** Never roll back during a live incident; use the fallback page instead (`api-key-auth-switch.md`, section 9; `dashboard-cannot-stop-a-run.md`).
