/** CF-97-80: describeRefusal maps the three research-refusal codes; everything else is left to the caller. */
import fs from "fs";
import path from "path";
import { describeRefusal, type RefusalCode } from "@/lib/api-refusals";

const ALL: RefusalCode[] = ["kill_switch_active", "job_too_large", "aborted_kill_switch", "research_job_running", "aborted_live_run"];
const REASONS: [string, string][] = [
  ["live_run_present", "A live run is active, so research is limited to 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols, or try again after the live run has stopped."],
  ["live_run_starting", "A live run is starting, so research is limited to 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols, or try again in a couple of minutes."],
  ["live_state_unknown", "The server could not check whether a live run is active, so research is limited to 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols, or try again in a couple of minutes."],
];
const env = (detail: unknown) => ({ detail });
// D-107 policy: no UI text tells anyone to clear, reset, turn off or disable the kill switch
// ("Run it again after the kill switch is cleared" is a condition, not an instruction).
const VERBS = "clear(?:ing)?|reset(?:ting)?|releas(?:e|ing)|disabl(?:e|ing)|deactivat(?:e|ing)|unlock(?:ing)?|lift(?:ing)?|turn(?:ing)?|(?<!kill[- ])switch(?:ing)?";
const INSTRUCTS_CLEARING = new RegExp(`\\b(?:${VERBS})\\b[^.]*\\bkill[- ]switch\\b|\\bkill[- ]switch\\b[^.]*\\b(?:${VERBS})\\b`, "i");
// The codes and reasons come from the source of describeRefusal, so a text added later is covered too.
const SOURCE = fs.readFileSync(path.resolve(__dirname, "../../lib/api-refusals.ts"), "utf8");
const CODES = [...SOURCE.matchAll(/^\s*case "(\w+)":/gm)].map((m) => m[1] as string);
const REASONS_IN_SOURCE = [...(/LIVE_REASONS[^{]*\{([^}]*)\}/.exec(SOURCE)?.[1] ?? "").matchAll(/^\s*(\w+):/gm)].map((m) => m[1] as string);

describe("describeRefusal", () => {
  it("kill_switch_active: says research is refused while the switch is on, and does not tell anyone to clear it", () => {
    const m = describeRefusal(env({ code: "kill_switch_active" }), ALL);
    expect(m).toBe("The kill switch is on: backtests, optimizations and model training are refused while it is on.");
    expect(m).not.toMatch(/clear|reset|turn (it )?off|admin/i);
  });

  it("job_too_large: shows the server's limit from the body, with a thousands separator", () => {
    expect(describeRefusal(env({ code: "job_too_large", max_bar_symbols: 50000 }), ALL)).toBe(
      "This request is too large: the server accepts at most 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols.",
    );
    expect(describeRefusal(env({ code: "job_too_large", max_bar_symbols: 1234567 }), ALL)).toContain("1,234,567 bar-symbols");
  });

  it.each([undefined, null, "50000", 0, -5, Number.NaN, Number.POSITIVE_INFINITY, {}, [1]])(
    "job_too_large with an unusable limit (%p) still gives a message, without a number",
    (limit) => {
      const m = describeRefusal(env({ code: "job_too_large", max_bar_symbols: limit }), ALL);
      expect(m).toBe("This request is too large for the server's limit. Reduce the date range or the number of symbols.");
    },
  );

  it.each([1.5, 1234.5, 5e-324, 1e308, 2 ** 53])("job_too_large with a non-integer or unsafe limit (%p) says no number", (limit) => {
    const m = describeRefusal(env({ code: "job_too_large", max_bar_symbols: limit }), ALL);
    expect(m).toBe("This request is too large for the server's limit. Reduce the date range or the number of symbols.");
  });

  it("aborted_kill_switch: stopped, nothing saved, rerun after the clear", () => {
    expect(describeRefusal(env({ code: "aborted_kill_switch" }), ALL)).toBe(
      "The optimization was stopped because the kill switch was turned on. Nothing was saved. Run it again after the kill switch is cleared.",
    );
  });

  it("research_job_running (live create / promote, Retry-After 5): a large job is finishing a step, nothing started, try again", () => {
    const m = describeRefusal(env({ code: "research_job_running" }), ALL);
    expect(m).toBe("A large research job is finishing its current step, so the live run could not start yet. Nothing was started. Try again in a few seconds.");
    expect(m).not.toMatch(/kill switch/i);
  });

  it("aborted_live_run: stopped so a live run could start, nothing saved; distinct from aborted_kill_switch", () => {
    const m = describeRefusal(env({ code: "aborted_live_run" }), ALL);
    expect(m).toBe("The optimization was stopped so that a live run could start. Nothing was saved. Run it again later, or with a smaller date range or fewer symbols.");
    expect(m).not.toBe(describeRefusal(env({ code: "aborted_kill_switch" }), ALL));
    expect(m).not.toMatch(/kill switch/i);
  });

  it.each(REASONS)("job_too_large with reason %s has its own message with the server's limit", (reason, text) => {
    expect(describeRefusal(env({ code: "job_too_large", max_bar_symbols: 50000, reason }), ALL)).toBe(text);
  });

  it.each(REASONS)("job_too_large with reason %s and no usable limit says 'a lower limit'", (reason) => {
    const m = describeRefusal(env({ code: "job_too_large", max_bar_symbols: "n/a", reason }), ALL);
    expect(m).toContain("research is limited to a lower limit.");
    expect(m).not.toMatch(/\d/);
  });

  it("job_too_large without a reason keeps the unchanged message", () => {
    expect(describeRefusal(env({ code: "job_too_large", max_bar_symbols: 50000 }), ALL)).toBe(
      "This request is too large: the server accepts at most 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols.",
    );
  });

  it.each([["<b>raw server text</b>"], ["live_run_present "], ["LIVE_RUN_PRESENT"], [""], ["constructor"], ["__proto__"], ["toString"], [7], [null], [["live_run_present"]], [{}]])(
    "job_too_large with an unknown or odd reason (%p) falls back to the plain message and never shows it",
    (reason) => {
      const m = describeRefusal(env({ code: "job_too_large", max_bar_symbols: 50000, reason }), ALL);
      expect(m).toBe("This request is too large: the server accepts at most 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols.");
    },
  );

  it("no raw server text or extra field is ever rendered", () => {
    const body = env({ code: "research_job_running", message: "internal host db-7 refused", run_id: "run-secret-1", reason: "live_run_present" });
    const m = describeRefusal(body, ALL) as string;
    expect(m).not.toMatch(/internal|db-7|run-secret/);
    const big = describeRefusal(env({ code: "job_too_large", max_bar_symbols: 50000, reason: "live_run_present", message: "db-7 says no" }), ALL) as string;
    expect(big).not.toMatch(/db-7/);
  });

  it("also reads the flat {code} shape (defence in depth, like getStructuredErrorCode)", () => {
    expect(describeRefusal({ code: "kill_switch_active" }, ALL)).toContain("kill switch is on");
    expect(describeRefusal({ code: "job_too_large", max_bar_symbols: 10 }, ALL)).toContain("at most 10 bar-symbols");
  });

  it("returns undefined for a code the call site does not accept", () => {
    expect(describeRefusal(env({ code: "aborted_kill_switch" }), ["kill_switch_active", "job_too_large"])).toBeUndefined();
    expect(describeRefusal(env({ code: "job_too_large" }), ["kill_switch_active"])).toBeUndefined();
    expect(describeRefusal(env({ code: "research_job_running" }), ["kill_switch_active", "job_too_large"])).toBeUndefined();
    expect(describeRefusal(env({ code: "aborted_live_run" }), ["aborted_kill_switch"])).toBeUndefined();
  });

  it.each([
    ["an unknown code", env({ code: "something_else" })],
    ["a pydantic error list", env([{ loc: ["body"], msg: "bad", type: "value_error" }])],
    ["a string detail", env("Run not found")],
    ["a plain string body", "upstream exploded"],
    ["a null body", null],
    ["undefined", undefined],
    ["a number", 42],
    ["an array", [1, 2]],
    ["a non-string code", env({ code: 409 })],
    ["an empty object", {}],
    ["detail null", env(null)],
    ["a nested detail", env(env({ code: "kill_switch_active" }))],
  ])("returns undefined, without throwing, for %s", (_name, body) => {
    expect(() => describeRefusal(body, ALL)).not.toThrow();
    expect(describeRefusal(body, ALL)).toBeUndefined();
  });

  it("no refusal message tells anyone to clear, reset, turn off or disable the kill switch (D-107 policy)", () => {
    expect(CODES.length).toBeGreaterThanOrEqual(5);
    expect(REASONS_IN_SOURCE.length).toBeGreaterThanOrEqual(3);
    const bodies = [
      ...CODES.map((code) => ({ code, max_bar_symbols: 50000 })),
      ...REASONS_IN_SOURCE.map((reason) => ({ code: "job_too_large", max_bar_symbols: 50000, reason })),
    ];
    for (const body of bodies) {
      const m = describeRefusal(env(body), CODES as RefusalCode[]) as string;
      expect(m).toBeDefined();
      expect(m).not.toMatch(INSTRUCTS_CLEARING);
    }
  });

  it.each([
    "Clear the kill switch to continue.", "Please turn off the kill switch and try again.", "Turn the kill switch off.",
    "Switch the kill switch off.", "Switch off the kill switch.", "Clearing the kill switch is required.", "Reset the kill-switch.",
    "Release the kill switch first.", "Deactivate the kill switch.", "Unlock the kill switch.", "Lift the kill switch.",
    "Disabling the kill switch will fix this.", "The kill switch is on; ask an admin to clear it.",
    "Reset the kill switch first.", "Disable the kill switch.",
  ])("the pin detects the instruction %p", (text) => {
    expect(text).toMatch(INSTRUCTS_CLEARING);
  });

  it("the pin accepts the conditional wording of aborted_kill_switch", () => {
    expect("Run it again after the kill switch is cleared.").not.toMatch(INSTRUCTS_CLEARING);
  });
});
