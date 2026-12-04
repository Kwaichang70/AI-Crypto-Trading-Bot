/**
 * CF-97-80: dashboard messages for the API's research refusals. The API answers
 *  - 409 `{"detail": {"code": "kill_switch_active"}}` on backtest / optimize / ml train / ml retrain
 *    while the kill switch is latched;
 *  - 422 `{"detail": {"code": "job_too_large", "max_bar_symbols": N}}` above the server's limit;
 *  - 409 `{"detail": {"code": "aborted_kill_switch"}}` when a running optimization is stopped
 *    after a latch (nothing saved).
 * `describeRefusal` returns the message for one of the codes a call site accepts, else
 * `undefined` so the caller keeps its generic text (an unknown code, or a body that is not
 * the `{"detail": {"code": ...}}` envelope, never throws).
 */

import { getStructuredErrorCode } from "@/lib/idempotency";

export type RefusalCode = "kill_switch_active" | "job_too_large" | "aborted_kill_switch";

const isPlainObject = (v: unknown): v is Record<string, unknown> =>
  v !== null && typeof v === "object" && !Array.isArray(v);

function maxBarSymbols(raw: unknown): number | undefined {
  const inner = isPlainObject(raw) && "detail" in raw ? raw.detail : raw;
  const n = isPlainObject(inner) ? inner.max_bar_symbols : undefined;
  return typeof n === "number" && Number.isFinite(n) && n > 0 ? n : undefined;
}

export function describeRefusal(detail: unknown, accepts: readonly RefusalCode[]): string | undefined {
  const code = getStructuredErrorCode(detail) as RefusalCode | undefined;
  if (!code || !accepts.includes(code)) return undefined;
  switch (code) {
    case "kill_switch_active":
      return "The kill switch is on: backtests, optimizations and model training are refused while it is on.";
    case "job_too_large": {
      const n = maxBarSymbols(detail);
      return n === undefined
        ? "This request is too large for the server's limit. Reduce the date range or the number of symbols."
        : `This request is too large: the server accepts at most ${n.toLocaleString("en-US")} bar-symbols (bars × symbols). Reduce the date range or the number of symbols.`;
    }
    case "aborted_kill_switch":
      return "The optimization was stopped because the kill switch was turned on. Nothing was saved. Run it again after the kill switch is cleared.";
  }
}
