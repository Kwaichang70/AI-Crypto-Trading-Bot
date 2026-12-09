/**
 * CF-97-80: the dashboard shows the specific messages for the research refusals at every
 * call site that submits a backtest, an optimization, ml/train or ml/retrain, and keeps the
 * generic text for an unknown code or a malformed body. Viewer/operator behaviour is not
 * touched (the controls stay behind <AdminOnly>; these suites run as an admin).
 */
import React from "react";
import { render, screen, waitFor, fireEvent, within } from "@testing-library/react";
import type { OptimizeResponse, Strategy, StrategyListResponse } from "@/lib/types";

const mockPush = jest.fn();
const mockToast = jest.fn();
jest.mock("next-auth/react", () => ({ useSession: () => ({ data: { user: { role: "admin" } }, status: "authenticated" }) }));
jest.mock("next/navigation", () => ({
  useRouter: () => ({ push: mockPush }),
  useSearchParams: () => ({ get: () => null }),
  useParams: () => ({ id: "22222222-2222-4222-8222-222222222222" }),
}));
jest.mock("@/components/ui/toast", () => ({ useToast: () => ({ toast: mockToast }) }));

const m = {
  fetchStrategies: jest.fn(),
  fetchStrategySchema: jest.fn(),
  createRun: jest.fn(),
  runOptimization: jest.fn(),
  fetchOptimizationRuns: jest.fn(),
  fetchOptimizationRun: jest.fn(),
  fetchModelVersions: jest.fn(),
  trainModel: jest.fn(),
  retrainModel: jest.fn(),
  activateModelVersion: jest.fn(),
  promoteRun: jest.fn(),
};
jest.mock("@/lib/api", () => ({
  fetchStrategies: (...a: unknown[]) => m.fetchStrategies(...a),
  fetchStrategySchema: (...a: unknown[]) => m.fetchStrategySchema(...a),
  createRun: (...a: unknown[]) => m.createRun(...a),
  runOptimization: (...a: unknown[]) => m.runOptimization(...a),
  fetchOptimizationRuns: (...a: unknown[]) => m.fetchOptimizationRuns(...a),
  fetchOptimizationRun: (...a: unknown[]) => m.fetchOptimizationRun(...a),
  fetchModelVersions: (...a: unknown[]) => m.fetchModelVersions(...a),
  trainModel: (...a: unknown[]) => m.trainModel(...a),
  retrainModel: (...a: unknown[]) => m.retrainModel(...a),
  activateModelVersion: (...a: unknown[]) => m.activateModelVersion(...a),
  promoteRun: (...a: unknown[]) => m.promoteRun(...a),
}));

import NewRunPage from "@/app/runs/new/page";
import OptimizePage from "@/app/optimize/page";
import OptimizationRunDetailPage from "@/app/optimize/[id]/page";
import ModelsPage from "@/app/models/page";
import { PromoteRunDialog } from "@/components/promote-run-dialog";

const KILL = "The kill switch is on: backtests, optimizations and model training are refused while it is on.";
const TOO_BIG = "This request is too large: the server accepts at most 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols.";
const ABORTED = "The optimization was stopped because the kill switch was turned on. Nothing was saved. Run it again after the kill switch is cleared.";
const RUNNING = "A large research job is finishing its current step, so the live run could not start yet. Nothing was started. Try again in a few seconds.";
const ABORTED_LIVE = "The optimization was stopped so that a live run could start. Nothing was saved. Run it again later, or with a smaller date range or fewer symbols.";
const REASON_TEXT: Record<string, string> = {
  live_run_present: "A live run is active, so research is limited to 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols, or try again after the live run has stopped.",
  live_run_starting: "A live run is starting, so research is limited to 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols, or try again in a couple of minutes.",
  live_state_unknown: "The server could not check whether a live run is active, so research is limited to 50,000 bar-symbols (bars × symbols). Reduce the date range or the number of symbols, or try again in a couple of minutes.",
};
const GENERIC_409 = "Conflict — the request could not be completed due to a conflict.";
const GENERIC_422 = "Validation error — check the request payload.";

type Failure = { ok: false; error: { status: number; message: string; detail?: unknown } };
type Case = readonly [string, Failure];
const fail = (status: number, message: string, detail: unknown): Failure => ({ ok: false, error: { status, message, detail } });
const killSwitch = fail(409, GENERIC_409, { detail: { code: "kill_switch_active" } });
const tooLarge = fail(422, GENERIC_422, { detail: { code: "job_too_large", max_bar_symbols: 50000 } });
const aborted = fail(409, GENERIC_409, { detail: { code: "aborted_kill_switch" } });
const running = fail(409, GENERIC_409, { detail: { code: "research_job_running" } });
const abortedLive = fail(409, GENERIC_409, { detail: { code: "aborted_live_run" } });
const tooLargeFor = (reason: unknown) => fail(422, GENERIC_422, { detail: { code: "job_too_large", max_bar_symbols: 50000, reason } });
const REASON_CASES: [string, Failure, string][] = Object.entries(REASON_TEXT).map(([r, t]) => [`job_too_large, reason ${r}`, tooLargeFor(r), t]);
const BAD_REASON = tooLargeFor("<b>raw server text</b>");
const unknownCode = fail(409, GENERIC_409, { detail: { code: "something_else" } });
const MALFORMED: Case[] = [
  ["a null body", fail(409, GENERIC_409, null)],
  ["a plain string", fail(409, GENERIC_409, "upstream exploded")],
  ["an error list", fail(422, GENERIC_422, { detail: [{ loc: ["body"], msg: "bad" }] })],
  ["no detail at all", { ok: false, error: { status: 409, message: GENERIC_409 } }],
];
// Codes that are not (all) accepted at a create-run site, or that are unknown, keep the generic text.
const NOT_CREATE_RUN: Case[] = [["an unknown code", unknownCode], ["aborted_kill_switch (not a create-run code)", aborted], ...MALFORMED];
const NOT_ML: Case[] = [["an unknown code", unknownCode], ["job_too_large (not an ml code)", tooLarge], ["aborted_kill_switch (not an ml code)", aborted], ...MALFORMED];

const STRATEGY: Strategy = {
  name: "momentum_breakout",
  displayName: "Momentum Breakout",
  version: "1.0.0",
  description: "",
  tags: [],
  parameterSchema: { type: "object", properties: { lookback: { type: "integer", default: 20 } } },
  allowedModes: ["backtest", "paper", "live"],
  status: "active",
};
const RESULTS: OptimizeResponse = {
  strategyName: "momentum_breakout",
  rankBy: "sharpe_ratio",
  symbols: ["BTC/EUR"],
  timeframe: "1h",
  totalCombinations: 1,
  completedCombinations: 1,
  failedCombinations: 0,
  elapsedSeconds: 1,
  entries: [{ rank: 1, params: { lookback: 5 }, metrics: {} }],
};
const MODEL = {
  id: "33333333-3333-4333-8333-333333333333", symbol: "BTC/USD", timeframe: "1h", trainedAt: "2026-01-01T00:00:00Z",
  accuracy: 0.6, nTradesUsed: 60, nBarsUsed: 500, labelMethod: "horizon", trigger: "manual", modelPath: "m.bin",
  isActive: false, extra: null,
};

beforeEach(() => {
  jest.clearAllMocks();
  m.fetchStrategies.mockResolvedValue({ ok: true, data: { strategies: [STRATEGY], total: 1 } as StrategyListResponse });
  m.fetchStrategySchema.mockResolvedValue({ ok: true, data: STRATEGY });
  m.fetchOptimizationRuns.mockResolvedValue({ ok: true, data: { items: [], total: 0, offset: 0, limit: 10 } });
  m.fetchOptimizationRun.mockResolvedValue({ ok: true, data: { ...RESULTS, optimizationRunId: "22222222-2222-4222-8222-222222222222", createdAt: "2026-01-01T00:00:00Z", costProfile: null } });
  m.fetchModelVersions.mockResolvedValue({ ok: true, data: { items: [MODEL], total: 1 } });
});

// ---------------------------------------------------------------------------
// runs/new (backtest create): app/runs/new/page.tsx submitCreateRun
// ---------------------------------------------------------------------------
async function submitNewRun(mode?: "paper") {
  render(<NewRunPage />);
  await screen.findByRole("button", { name: /^Start Run/ });
  if (mode) fireEvent.click(screen.getByRole("radio", { name: new RegExp(mode, "i") }));
  const start = screen.getByRole("button", { name: /^Start Run/ });
  await waitFor(() => expect(start).toBeEnabled());
  fireEvent.click(start);
  await waitFor(() => expect(m.createRun).toHaveBeenCalledTimes(1));
}

describe("new run (backtest)", () => {
  it.each([
    ["kill_switch_active", killSwitch, KILL],
    ["job_too_large (shows the server's limit)", tooLarge, TOO_BIG],
  ])("%s", async (_n, response, text) => {
    m.createRun.mockResolvedValue(response);
    await submitNewRun();
    expect(await screen.findByText(text)).toBeInTheDocument();
  });

  it.each(REASON_CASES)("%s", async (_n, response, text) => {
    m.createRun.mockResolvedValue(response);
    await submitNewRun();
    expect(await screen.findByText(text)).toBeInTheDocument();
  });

  it("an unknown reason falls back to the plain job_too_large text and shows no server text", async () => {
    m.createRun.mockResolvedValue(BAD_REASON);
    await submitNewRun();
    expect(await screen.findByText(TOO_BIG)).toBeInTheDocument();
    expect(screen.queryByText(/raw server text/)).not.toBeInTheDocument();
  });

  it.each([["research_job_running", running], ["aborted_live_run", abortedLive]])(
    "%s is not a backtest-create code: generic text",
    async (_n, response) => {
      m.createRun.mockResolvedValue(response);
      await submitNewRun();
      expect(await screen.findByText(GENERIC_409)).toBeInTheDocument();
    },
  );

  it("aborted_kill_switch is not a create-run code: generic text", async () => {
    m.createRun.mockResolvedValue(aborted);
    await submitNewRun();
    expect(await screen.findByText(GENERIC_409)).toBeInTheDocument();
    expect(screen.queryByText(ABORTED)).not.toBeInTheDocument();
  });

  it("an unknown code keeps the generic message", async () => {
    m.createRun.mockResolvedValue(unknownCode);
    await submitNewRun();
    expect(await screen.findByText(GENERIC_409)).toBeInTheDocument();
  });

  it.each(MALFORMED)("%s does not crash and keeps the generic message", async (_n, response) => {
    m.createRun.mockResolvedValue(response);
    await submitNewRun();
    expect(await screen.findByText(response.error.message)).toBeInTheDocument();
  });

  it("a paper run refused with kill_switch_active keeps the generic text (the research wording would be wrong)", async () => {
    m.createRun.mockResolvedValue(killSwitch);
    await submitNewRun("paper");
    expect(await screen.findByText(GENERIC_409)).toBeInTheDocument();
    expect(screen.queryByText(KILL)).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// runs/new, live create (409 research_job_running, Retry-After 5)
// ---------------------------------------------------------------------------
async function submitLiveRun() {
  render(<NewRunPage />);
  await screen.findByRole("button", { name: /^Start Run/ });
  fireEvent.click(screen.getByRole("radio", { name: /live/i }));
  const start = screen.getByRole("button", { name: /^Start Run/ });
  await waitFor(() => expect(start).toBeEnabled());
  fireEvent.click(start);
  const dialog = await screen.findByRole("dialog");
  fireEvent.change(within(dialog).getByLabelText(/Live trading confirmation token/i), { target: { value: "typed-token" } });
  fireEvent.click(within(dialog).getByRole("button", { name: "Start Live Run" }));
  await waitFor(() => expect(m.createRun).toHaveBeenCalledTimes(1));
}

describe("new run (live)", () => {
  it("research_job_running: says a large job is finishing a step and to try again; nothing is retried automatically", async () => {
    m.createRun.mockResolvedValue(running);
    await submitLiveRun();
    expect(await screen.findByText(RUNNING)).toBeInTheDocument();
    await new Promise((r) => setTimeout(r, 150));
    expect(m.createRun).toHaveBeenCalledTimes(1);
    // the one visible way to try again is the Start Run button, still enabled
    expect(screen.getByRole("button", { name: /^Start Run/ })).toBeEnabled();
  });

  it.each([
    ["kill_switch_active", killSwitch],
    ["job_too_large", tooLarge],
    ["aborted_live_run", abortedLive],
    ...NOT_CREATE_RUN,
  ] as Case[])("%s keeps the generic text for a live create", async (_n, response) => {
    m.createRun.mockResolvedValue(response);
    await submitLiveRun();
    expect(await screen.findByText(response.error.message)).toBeInTheDocument();
    expect(screen.queryByText(RUNNING)).not.toBeInTheDocument();
  });

  it("a paper run refused with research_job_running keeps the generic text", async () => {
    m.createRun.mockResolvedValue(running);
    await submitNewRun("paper");
    expect(await screen.findByText(GENERIC_409)).toBeInTheDocument();
    expect(screen.queryByText(RUNNING)).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// promote dialog (409 research_job_running, Retry-After 5)
// ---------------------------------------------------------------------------
describe("promote to live", () => {
  async function promote(response: unknown) {
    m.promoteRun.mockResolvedValue(response);
    render(<PromoteRunDialog sourceRunId="33333333-3333-4333-8333-333333333333" onClose={jest.fn()} onPromoted={jest.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Promote…" }));
    fireEvent.change(await screen.findByLabelText(/Live trading confirmation token/i), { target: { value: "typed-token" } });
    fireEvent.click(screen.getByRole("button", { name: "Promote" }));
    await waitFor(() => expect(m.promoteRun).toHaveBeenCalledTimes(1));
  }

  it("research_job_running: the message, no automatic retry, the Promote… button is the single try again", async () => {
    await promote(running);
    expect(await screen.findByText(RUNNING)).toBeInTheDocument();
    await new Promise((r) => setTimeout(r, 150));
    expect(m.promoteRun).toHaveBeenCalledTimes(1);
    expect(screen.getByRole("button", { name: "Promote…" })).toBeEnabled();
  });

  it.each([
    ["kill_switch_active", killSwitch],
    ["job_too_large", tooLarge],
    ["aborted_live_run", abortedLive],
    ...NOT_CREATE_RUN,
  ] as Case[])("%s keeps the generic text", async (_n, response) => {
    await promote(response);
    expect(await screen.findByText(response.error.message)).toBeInTheDocument();
    expect(screen.queryByText(RUNNING)).not.toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// optimize page: runOptimization (error phase) and its Launch Run
// ---------------------------------------------------------------------------
async function submitOptimization() {
  render(<OptimizePage />);
  await screen.findByRole("option", { name: "momentum_breakout" });
  fireEvent.change(screen.getAllByRole("combobox")[0]!, { target: { value: "momentum_breakout" } });
  await waitFor(() => expect(m.fetchStrategySchema).toHaveBeenCalledWith("momentum_breakout"));
  const add = await screen.findByRole("button", { name: /Add Parameter/ });
  await waitFor(() => expect(add).not.toBeDisabled());
  fireEvent.click(add);
  fireEvent.change(screen.getByPlaceholderText(/Comma-separated/), { target: { value: "5, 10" } });
  fireEvent.click(screen.getByRole("button", { name: "Run Optimization" }));
  await waitFor(() => expect(m.runOptimization).toHaveBeenCalledTimes(1));
}

describe("optimize page: Run Optimization", () => {
  it.each([
    ["kill_switch_active", killSwitch, KILL],
    ["job_too_large (shows the server's limit)", tooLarge, TOO_BIG],
    ["aborted_kill_switch (stopped, nothing saved, rerun after the clear)", aborted, ABORTED],
  ])("%s", async (_n, response, text) => {
    m.runOptimization.mockResolvedValue(response);
    await submitOptimization();
    expect(await screen.findByText(text)).toBeInTheDocument();
  });

  it("aborted_live_run is shown distinctly from aborted_kill_switch", async () => {
    m.runOptimization.mockResolvedValue(abortedLive);
    await submitOptimization();
    expect(await screen.findByText(ABORTED_LIVE)).toBeInTheDocument();
    expect(screen.queryByText(ABORTED)).not.toBeInTheDocument();
  });

  it.each(REASON_CASES)("%s", async (_n, response, text) => {
    m.runOptimization.mockResolvedValue(response);
    await submitOptimization();
    expect(await screen.findByText(text)).toBeInTheDocument();
  });

  it("research_job_running is not an optimize code: generic text", async () => {
    m.runOptimization.mockResolvedValue(running);
    await submitOptimization();
    expect(await screen.findByText(GENERIC_409)).toBeInTheDocument();
  });

  it("an unknown code keeps the generic message", async () => {
    m.runOptimization.mockResolvedValue(unknownCode);
    await submitOptimization();
    expect(await screen.findByText(GENERIC_409)).toBeInTheDocument();
  });

  it.each(MALFORMED)("%s does not crash and keeps the generic message", async (_n, response) => {
    m.runOptimization.mockResolvedValue(response);
    await submitOptimization();
    expect(await screen.findByText(response.error.message)).toBeInTheDocument();
  });
});

describe("optimize page: Launch Run on a result row", () => {
  async function launch(response: unknown) {
    m.runOptimization.mockResolvedValue({ ok: true, data: RESULTS });
    m.createRun.mockResolvedValue(response);
    await submitOptimization();
    fireEvent.click(await screen.findByRole("button", { name: "Launch Run" }));
    await waitFor(() => expect(m.createRun).toHaveBeenCalledTimes(1));
  }

  it.each([
    ["kill_switch_active", killSwitch, KILL],
    ["job_too_large (shows the server's limit)", tooLarge, TOO_BIG],
  ])("%s", async (_n, response, text) => {
    await launch(response);
    expect(await screen.findByText(text)).toBeInTheDocument();
  });

  it.each(NOT_CREATE_RUN)("%s keeps the generic 'Failed to launch run' text", async (_n, response) => {
    await launch(response);
    expect(await screen.findByText(`Failed to launch run: ${response.error.message}`)).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// optimize/[id] page: Launch Run
// ---------------------------------------------------------------------------
describe("saved optimization page: Launch Run", () => {
  async function launch(response: unknown) {
    m.createRun.mockResolvedValue(response);
    render(<OptimizationRunDetailPage />);
    fireEvent.click(await screen.findByRole("button", { name: "Launch Run" }));
    await waitFor(() => expect(m.createRun).toHaveBeenCalledTimes(1));
  }

  it.each([
    ["kill_switch_active", killSwitch, KILL],
    ["job_too_large (shows the server's limit)", tooLarge, TOO_BIG],
  ])("%s", async (_n, response, text) => {
    await launch(response);
    expect(await screen.findByText(text)).toBeInTheDocument();
  });

  it.each(NOT_CREATE_RUN)("%s keeps the generic 'Failed to launch run' text", async (_n, response) => {
    await launch(response);
    expect(await screen.findByText(`Failed to launch run: ${response.error.message}`)).toBeInTheDocument();
  });
});

// ---------------------------------------------------------------------------
// models page: Train and Retrain (toast)
// ---------------------------------------------------------------------------
describe.each([
  ["Train", "trainModel"],
  ["Retrain", "retrainModel"],
] as const)("models page: %s", (button, fn) => {
  async function press(response: unknown) {
    m[fn].mockResolvedValue(response);
    render(<ModelsPage />);
    await screen.findByText("BTC/USD");
    fireEvent.change(screen.getByLabelText("Retrain symbol"), { target: { value: "BTC/USD" } });
    fireEvent.click(screen.getByRole("button", { name: button }));
    await waitFor(() => expect(m[fn]).toHaveBeenCalledTimes(1));
  }

  it("kill_switch_active: the research refusal wording, as an error toast", async () => {
    await press(killSwitch);
    await waitFor(() => expect(mockToast).toHaveBeenCalledWith(KILL, "error"));
  });

  it.each(NOT_ML)("%s keeps the generic toast", async (_n, response) => {
    await press(response);
    await waitFor(() => expect(mockToast).toHaveBeenCalledWith(response.error.message, "error"));
  });
});
