/**
 * CF-97-80: dashboard messages for the API's research refusals. The API answers
 *  - 409 `{"detail": {"code": "kill_switch_active"}}` on backtest / optimize / ml train / ml retrain
 *    while the kill switch is latched;
 *  - 422 `{"detail": {"code": "job_too_large", "max_bar_symbols": N}}` above the server's limit;
 *  - 409 `{"detail": {"code": "aborted_kill_switch"}}` when a running optimization is stopped
 *    after a latch (nothing saved).
 * CF-97-101 / CF-97-108 add (apps/api, routers/runs.py:1148 and :3175, routers/optimize.py:581,
 * services/research_size.py:90-96, services/admission.py:60-70):
 *  - 409 `{"detail": {"code": "research_job_running"}}` with `Retry-After: 5` on a live create
 *    and on a promote while a large research job finishes its current step;
 *  - 409 `{"detail": {"code": "aborted_live_run"}}` on optimize stopped so a live run can start;
 *  - 422 `job_too_large` may carry `reason`: live_run_present, live_run_starting or
 *    live_state_unknown (with `max_bar_symbols` lowered to the live floor). Any other value,
 *    or none, gives the plain job_too_large text; no server text is ever shown.
 * `describeRefusal` returns the message for one of the codes a call site accepts, else
 * `undefined` so the caller keeps its generic text (an unknown code, or a body that is not
 * the `{"detail": {"code": ...}}` envelope, never throws).
 */

import { getStructuredErrorCode } from "@/lib/idempotency";

export type RefusalCode =
  | "kill_switch_active"
  | "job_too_large"
  | "aborted_kill_switch"
  | "research_job_running"
  | "aborted_live_run";

const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  v !== null && typeof v === "object" && !Array.isArray(v);

function maxBarSymbols(raw: unknown): number | undefined {
  const inner = isPlainObject(raw) && "detail" in raw ? raw.detail : raw;
  const n = isPlainObject(inner) ? inner.max_bar_symbols : undefined;
  return typeof n === "number" && Number.isSafeInteger(n) && n > 0 ? n : undefined;
}

function reasonOf(raw: unknown): string | undefined {
  const inner = isPlainObject(raw) && "detail" in raw ? raw.detail : raw;
  return isPlainObject(inner) && typeof inner.reason === "string" ? inner.reason : undefined;
}

const LIVE_REASONS: Record<string, string> = {
  live_run_present: "A live run is active, so research is limited to",
  live_run_starting: "A live run is starting, so research is limited to",
  live_state_unknown: "The server could not check whether a live run is active, so research is limited to",
};

export function describeRefusal(detail: unknown, accepts: readonly RefusalCode[]): string | undefined {
  const code = getStructuredErrorCode(detail) as RefusalCode | undefined;
  if (!code || !accepts.includes(code)) return undefined;
  switch (code) {
    case "kill_switch_active":
      return "The kill switch is on: backtests, optimizations and model training are refused while it is on.";
    case "job_too_large": {
      const n = maxBarSymbols(detail);
      const reason = reasonOf(detail);
      if (reason !== undefined && Object.hasOwn(LIVE_REASONS, reason)) {
        const limit = n === undefined ? "a lower limit" : `${n.toLocaleString("en-US")} bar-symbols (bars × symbols)`;
        const again = reason === "live_run_present" ? "after the live run has stopped" : "in a couple of minutes";
        return `${LIVE_REASONS[reason]} ${limit}. Reduce the date range or the number of symbols, or try again ${again}.`;
      }
      return n === undefined
        ? "This request is too large for the server's limit. Reduce the date range or the number of symbols."
        : `This request is too large: the server accepts at most ${n.toLocaleString("en-US")} bar-symbols (bars × symbols). Reduce the date range or the number of symbols.`;
    }
    case "aborted_kill_switch":
      return "The optimization was stopped because the kill switch was turned on. Nothing was saved. Run it again after the kill switch is cleared.";
    case "research_job_running":
      return "A large research job is finishing its current step, so the live run could not start yet. Nothing was started. Try again in a few seconds.";
    case "aborted_live_run":
      return "The optimization was stopped so that a live run could start. Nothing was saved. Run it again later, or with a smaller date range or fewer symbols.";
  }
}
