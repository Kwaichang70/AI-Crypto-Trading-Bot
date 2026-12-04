/** CF-97-80: describeRefusal maps the three research-refusal codes; everything else is left to the caller. */
import { describeRefusal, type RefusalCode } from "@/lib/api-refusals";

const ALL: RefusalCode[] = ["kill_switch_active", "job_too_large", "aborted_kill_switch"];
const env = (detail: unknown) => ({ detail });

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

  it("aborted_kill_switch: stopped, nothing saved, rerun after the clear", () => {
    expect(describeRefusal(env({ code: "aborted_kill_switch" }), ALL)).toBe(
      "The optimization was stopped because the kill switch was turned on. Nothing was saved. Run it again after the kill switch is cleared.",
    );
  });

  it("also reads the flat {code} shape (defence in depth, like getStructuredErrorCode)", () => {
    expect(describeRefusal({ code: "kill_switch_active" }, ALL)).toContain("kill switch is on");
    expect(describeRefusal({ code: "job_too_large", max_bar_symbols: 10 }, ALL)).toContain("at most 10 bar-symbols");
  });

  it("returns undefined for a code the call site does not accept", () => {
    expect(describeRefusal(env({ code: "aborted_kill_switch" }), ["kill_switch_active", "job_too_large"])).toBeUndefined();
    expect(describeRefusal(env({ code: "job_too_large" }), ["kill_switch_active"])).toBeUndefined();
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
});
