"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { fetchOptimizationRun, createRun } from "@/lib/api";
import { describeRefusal } from "@/lib/api-refusals";
import type { OptimizeResponse, OptimizeEntry } from "@/lib/types";
import { Header } from "@/components/layout/header";
import { DataTable } from "@/components/ui/data-table";
import { buildResultColumns } from "../result-columns";
import { CostProfileBadge } from "@/components/ui/cost-profile-badge";
import { costProfileField, relaunchCostProfile } from "@/lib/cost-profile";
import {
  classifyIdempotencyError,
  getStructuredErrorCode,
  IDEMPOTENCY_CLIENT_ERROR_MESSAGE,
  IDEMPOTENCY_IN_PROGRESS_MESSAGE,
  IDEMPOTENCY_REUSED_MESSAGE,
  useIdempotencyKey,
  useSubmitLock,
} from "@/lib/idempotency";

// ---------------------------------------------------------------------------
// Page phase discriminated union
// ---------------------------------------------------------------------------

type PagePhase =
  | { kind: "loading" }
  | { kind: "loaded"; data: OptimizeResponse }
  | { kind: "error"; message: string };

// ---------------------------------------------------------------------------
// Detail page
// ---------------------------------------------------------------------------

export default function OptimizationRunDetailPage() {
  const router = useRouter();
  // useParams() is the codebase-standard pattern for client components in Next.js
  // App Router — matches runs/[id]/page.tsx and is forward-compatible with Next.js 15+.
  const rawParams = useParams();
  const id = typeof rawParams.id === "string" ? rawParams.id : "";

  const [phase, setPhase] = useState<PagePhase>({ kind: "loading" });
  const [launchingRank, setLaunchingRank] = useState<number | null>(null);
  const [launchError, setLaunchError] = useState<string | null>(null);
  const [launchCapital, setLaunchCapital] = useState("10000");
  // WP7.0 (SY-70-19/20, C-2): see the sibling optimize list page for the
  // same-lock-shared-across-entries / distinct-key-per-entry rationale.
  const launchIdempotency = useIdempotencyKey();
  const launchSubmitLock = useSubmitLock();

  useEffect(() => {
    if (!id) {
      setPhase({ kind: "error", message: "Invalid optimization run ID." });
      return;
    }
    setPhase({ kind: "loading" });
    fetchOptimizationRun(id).then((r) => {
      if (r.ok) {
        setPhase({ kind: "loaded", data: r.data });
      } else {
        setPhase({ kind: "error", message: r.error.message });
      }
    });
  }, [id]);

  async function handleLaunchRun(entry: OptimizeEntry) {
    if (phase.kind !== "loaded") return;
    if (!launchSubmitLock.tryAcquire()) return;
    setLaunchingRank(entry.rank);
    setLaunchError(null);

    const body = {
      strategyName: phase.data.strategyName,
      strategyParams: entry.params,
      symbols: [...phase.data.symbols],
      timeframe: phase.data.timeframe,
      mode: "backtest" as const,
      initialCapital: launchCapital,
      backtestStart: null,
      backtestEnd: null,
      // WP2.1b: price the launched backtest like the optimization (registry
      // profiles, including the default id and explicit legacy_* ids, are
      // pinned; inferred / invalid / unknown fall back to the platform default).
      ...costProfileField(relaunchCostProfile(phase.data)),
    };

    try {
      const idempotencyKey = launchIdempotency.keyFor(JSON.stringify(body));
      const result = await createRun(body, { idempotencyKey });

      if (result.ok) {
        launchIdempotency.reset();
        router.push(`/runs/${result.data.id}`);
        return;
      }

      const outcome = classifyIdempotencyError(result.error.detail);
      if (outcome.kind === "in_progress") {
        setLaunchError(IDEMPOTENCY_IN_PROGRESS_MESSAGE);
        return;
      }
      if (outcome.kind === "reused") {
        launchIdempotency.reset();
        setLaunchError(IDEMPOTENCY_REUSED_MESSAGE);
        return;
      }
      if (outcome.kind === "client_error") {
        console.error("idempotency client error", getStructuredErrorCode(result.error.detail));
        launchIdempotency.reset();
        setLaunchError(IDEMPOTENCY_CLIENT_ERROR_MESSAGE);
        return;
      }
      setLaunchError(describeRefusal(result.error.detail, ["kill_switch_active", "job_too_large"]) ?? `Failed to launch run: ${result.error.message}`);
    } finally {
      setLaunchingRank(null);
      launchSubmitLock.release();
    }
  }

  // --- Loading state ---
  if (phase.kind === "loading") {
    return (
      <div className="flex-1 space-y-6 p-6">
        <div className="h-5 w-40 animate-pulse rounded bg-slate-800" />
        <div className="h-8 w-96 animate-pulse rounded bg-slate-800" />
        <div className="h-12 w-full animate-pulse rounded-xl bg-slate-800" />
        <div className="h-64 w-full animate-pulse rounded-xl bg-slate-800" />
      </div>
    );
  }

  // --- Error state ---
  if (phase.kind === "error") {
    return (
      <div className="flex-1 space-y-4 p-6">
        <Link
          href="/optimize"
          className="text-sm text-indigo-400 hover:underline"
        >
          Back to Optimize
        </Link>
        <div className="rounded-lg border border-red-800 bg-red-900/20 px-4 py-3 text-sm text-red-400">
          {phase.message}
        </div>
      </div>
    );
  }

  // --- Loaded state ---
  const { data } = phase;

  return (
    <div className="flex-1 space-y-6 p-6">
      {/* Back link */}
      <Link
        href="/optimize"
        className="text-sm text-slate-500 hover:text-slate-300 hover:underline"
      >
        Back to Optimize
      </Link>

      {/* Page header */}
      <Header
        title={`Optimization: ${data.strategyName}`}
        subtitle={`${data.timeframe} · ${data.symbols.join(", ")} · ranked by ${data.rankBy}`}
      />

      {/* Summary bar */}
      <div className="card p-4">
        <div className="flex flex-wrap items-center gap-4 text-sm">
          <span className="text-slate-400">
            Strategy: <span className="text-slate-200">{data.strategyName}</span>
          </span>
          <span className="text-slate-600">·</span>
          <span className="text-slate-400">
            Ranked by: <span className="text-indigo-300">{data.rankBy}</span>
          </span>
          <span className="text-slate-600">·</span>
          <span className="text-slate-400">
            Combinations:{" "}
            <span className="text-slate-200">
              {data.completedCombinations}/{data.totalCombinations}
            </span>
          </span>
          {data.failedCombinations > 0 && (
            <>
              <span className="text-slate-600">·</span>
              <span className="text-amber-400">{data.failedCombinations} failed</span>
            </>
          )}
          <span className="text-slate-600">·</span>
          <span className="text-slate-400">
            Elapsed: <span className="text-slate-200">{data.elapsedSeconds}s</span>
          </span>
          <span className="text-slate-600">·</span>
          {/* WP2.1b: NULL / missing costProfile reads as legacy costs */}
          <span className="text-slate-400" data-testid="optimize-cost-line">
            Costs: <CostProfileBadge value={data} showId />
          </span>
        </div>
      </div>

      {/* Launch configuration */}
      <div className="card p-4">
        <div className="flex flex-wrap items-center gap-4">
          <h2 className="text-sm font-semibold text-slate-700 dark:text-slate-300">
            Launch Configuration
          </h2>
          <div className="flex items-center gap-2">
            <label
              htmlFor="launch-capital"
              className="text-sm text-slate-500 dark:text-slate-400"
            >
              Initial Capital:
            </label>
            <input
              id="launch-capital"
              type="number"
              value={launchCapital}
              onChange={(e) => setLaunchCapital(e.target.value)}
              min="100"
              step="100"
              className="w-32 rounded-lg border border-slate-300 bg-white px-2 py-1 text-sm text-slate-900 focus:border-indigo-500 focus:outline-none focus:ring-1 focus:ring-indigo-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
            />
          </div>
          <p className="text-xs text-slate-500">
            Applied to all runs launched from this page. Saved optimization results do not store the original capital.
          </p>
        </div>
      </div>

      {/* Launch error banner */}
      {launchError && (
        <div className="rounded-lg border border-red-700/50 bg-red-900/20 p-3 text-sm text-red-400">
          {launchError}
        </div>
      )}

      {/* Results table */}
      {data.entries.length === 0 ? (
        <div className="card p-6 text-center text-sm text-slate-500">
          No results were saved for this optimization run.
        </div>
      ) : (
        <div className="card overflow-hidden">
          <DataTable
            columns={buildResultColumns(data.rankBy, launchingRank, handleLaunchRun)}
            data={[...data.entries]}
            keyExtractor={(e) => String(e.rank)}
            emptyMessage="No results"
          />
        </div>
      )}
    </div>
  );
}
