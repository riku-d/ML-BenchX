/**
 * Six models being fitted, as it happens.
 *
 * Every number here was measured by the server and sent on an event: the scores, the
 * per-model durations, the spans each fit occupied, how many were running at once. The
 * component's job is to arrange them, not to estimate anything.
 *
 * Three things this deliberately does not do
 * ------------------------------------------
 * **No percentage while a model is fitting.** Nothing knows how far through a fit is —
 * not the server, not sklearn, not this. A bar that filled steadily would be inventing
 * the one quantity nobody has. A running lane shows elapsed time, which is a fact, and
 * a shimmer, which claims nothing.
 *
 * **No worker count dressed up as parallelism.** The headline reads the number of lanes
 * actually running at this moment, and afterwards the overlap the server *measured*
 * from the spans. Configuration says three workers; whether three things really ran at
 * once is a different question, and the Gantt below is the evidence either way.
 *
 * **No hiding what the executor cost.** Under Celery the fits are a fraction of the
 * wall clock and the broker is the rest. That is reported, because a reader deciding
 * whether distributing the work helped needs the number that says it did not.
 */

import { useEffect, useMemo, useState } from "react";
import { Check, CircleDashed, Loader2, TriangleAlert } from "lucide-react";

import type { Leaderboard, TrainProgressEvent, TrainingJob } from "../api";
import { Badge } from "../components/ui";

type LaneState = "queued" | "running" | "succeeded" | "failed" | "skipped";

interface Lane {
  family: string;
  label: string;
  state: LaneState;
  /** The primary metric, once scored. */
  score: number | null;
  trainMs: number | null;
  reason: string | null;
  /** Wall-clock epoch seconds, as the server recorded them. */
  started: number | null;
  finished: number | null;
}

function seconds(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
}

/** Elapsed milliseconds since this component first saw the key, on this machine's clock. */
function useElapsed(key: string | null): number {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (key === null) {
      setElapsed(0);
      return;
    }
    const start = Date.now();
    setElapsed(0);
    const timer = window.setInterval(() => setElapsed(Date.now() - start), 100);
    return () => window.clearInterval(timer);
  }, [key]);
  return elapsed;
}

// ---------------------------------------------------------------------------------
// One lane
// ---------------------------------------------------------------------------------

function LaneRow({
  lane,
  best,
  baseline,
  metric,
  rank,
}: {
  lane: Lane;
  /** The top score, so bars are proportional to each other rather than to 1. */
  best: number | null;
  baseline: number | null;
  metric: string;
  rank: number | null;
}) {
  // A bar's colour is whether the model beat guessing, not where it came in the
  // ranking. Measured on a near-signal-free dataset, five of six models scored *below*
  // the trivial baseline and every bar was still drawn in the same approving green,
  // filling 96% of its track — because 0.487 out of a best of 0.509 is, literally,
  // nearly all of it. Proportional and misleading at the same time. The ranking already
  // says which came first; the colour is reserved for the question that matters.
  const beaten = baseline !== null && lane.score !== null ? lane.score > baseline : null;
  const elapsed = useElapsed(lane.state === "running" ? lane.family : null);
  const scored = lane.score !== null && Number.isFinite(lane.score);

  // Width is relative to the best score, with a floor so a weak model is still a
  // visible bar rather than a sliver that looks like a failure. A negative score —
  // R² can be — is drawn as nothing and labelled, not folded to zero silently.
  const fraction =
    scored && best && best > 0 ? Math.max(0, Math.min(1, (lane.score as number) / best)) : 0;

  return (
    <li className="fade grid grid-cols-[1.2rem_9.5rem_1fr_5rem] items-center gap-2 py-1">
      <span className="justify-self-center" aria-hidden="true">
        {lane.state === "running" ? (
          <Loader2 size={12} className="spin text-[var(--color-accent)]" />
        ) : lane.state === "succeeded" ? (
          <Check size={12} className="text-[var(--color-good)]" />
        ) : lane.state === "queued" ? (
          <CircleDashed size={12} className="text-faint" />
        ) : (
          <TriangleAlert size={12} className="text-[var(--color-warn)]" />
        )}
      </span>

      <span className="min-w-0 truncate text-[12px] text-text">
        {rank ? <span className="mr-1 text-faint tabular-nums">{rank}.</span> : null}
        {lane.label}
      </span>

      <span className="relative h-5 overflow-hidden rounded bg-[var(--color-sunken)]">
        {lane.state === "running" ? (
          <span className="sweep absolute inset-0 block" aria-hidden="true" />
        ) : null}
        {scored ? (
          <span
            className={`absolute inset-y-0 left-0 rounded ring-1 transition-[width] duration-300 ${
              beaten === false
                ? "bg-[var(--color-warn)]/20 ring-[var(--color-warn)]/35"
                : "bg-[var(--color-accent)]/35 ring-[var(--color-accent)]/45"
            }`}
            style={{ width: `${Math.max(fraction * 100, 2)}%` }}
          />
        ) : null}
        {/* The bar is not the only place the number lives; see the column to the right. */}
        <span className="absolute inset-y-0 left-2 flex items-center text-[11px] text-muted">
          {lane.state === "queued"
            ? "queued"
            : lane.state === "running"
              ? `fitting · ${seconds(elapsed)}`
              : lane.state === "failed" || lane.state === "skipped"
                ? (lane.reason ?? "no result")
                : lane.trainMs !== null
                  ? seconds(lane.trainMs)
                  : ""}
        </span>
        {baseline !== null && best && best > 0 ? (
          <span
            className="absolute inset-y-0 w-px bg-[var(--color-warn)]/70"
            style={{ left: `${Math.max(0, Math.min(1, baseline / best)) * 100}%` }}
            aria-hidden="true"
          />
        ) : null}
      </span>

      <span
        className={`text-right text-[12px] tabular-nums ${
          !scored ? "text-faint" : beaten === false ? "text-[var(--color-warn)]" : "text-text"
        }`}
        title={
          scored
            ? `${metric} = ${lane.score}${
                beaten === false ? " — below the trivial baseline" : ""
              }`
            : undefined
        }
      >
        {scored ? (lane.score as number).toFixed(4) : "—"}
      </span>
    </li>
  );
}

// ---------------------------------------------------------------------------------
// The evidence that things overlapped
// ---------------------------------------------------------------------------------

function Gantt({ lanes }: { lanes: Lane[] }) {
  const spans = lanes.filter(
    (lane) => lane.started !== null && lane.finished !== null,
  ) as (Lane & { started: number; finished: number })[];
  if (spans.length < 2) return null;

  const origin = Math.min(...spans.map((s) => s.started));
  const end = Math.max(...spans.map((s) => s.finished));
  const width = Math.max(end - origin, 0.001);

  return (
    <div className="space-y-1">
      <p className="text-[11px] text-faint">
        When each fit actually ran, from the spans the server recorded. Overlapping bars
        are the parallelism; bars in a row are not.
      </p>
      <ul className="space-y-0.5">
        {spans.map((lane) => (
          <li key={lane.family} className="grid grid-cols-[9.5rem_1fr] items-center gap-2">
            <span className="truncate text-[11px] text-muted">{lane.label}</span>
            <span className="relative h-2.5 rounded bg-[var(--color-sunken)]">
              <span
                className="absolute inset-y-0 rounded bg-[var(--color-accent)]/55"
                style={{
                  left: `${((lane.started - origin) / width) * 100}%`,
                  width: `${Math.max(((lane.finished - lane.started) / width) * 100, 1)}%`,
                }}
              />
            </span>
          </li>
        ))}
      </ul>
      <p className="text-right text-[10px] text-faint tabular-nums">
        {seconds(width * 1000)} end to end
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------------

export function TrainingTheatre({
  events,
  job,
  board,
  running,
}: {
  events: TrainProgressEvent[];
  job: TrainingJob | null;
  /** Available once the job has finished; supplies the ranking and the baseline. */
  board: Leaderboard | null;
  running: boolean;
}) {
  const view = useMemo(() => {
    const lanes = new Map<string, Lane>();
    let opening: TrainProgressEvent | null = null;
    let terminal: TrainProgressEvent | null = null;
    let baselineFact: string | null = null;
    let baselineMetrics: Record<string, number> | undefined;
    let metricName: string | null = null;
    let current: TrainProgressEvent | null = null;

    const ensure = (family: string, label?: string): Lane => {
      const existing = lanes.get(family);
      if (existing) {
        if (label && existing.label === family) existing.label = label;
        return existing;
      }
      const made: Lane = {
        family,
        label: label ?? family,
        state: "queued",
        score: null,
        trainMs: null,
        reason: null,
        started: null,
        finished: null,
      };
      lanes.set(family, made);
      return made;
    };

    for (const one of events) {
      current = one;
      const evidence = one.evidence as Record<string, unknown>;

      if (one.phase === "job" || one.phase === "queued") {
        if (one.state === "started") {
          opening = one;
          const families = (evidence.families as string[] | undefined) ?? [];
          const labels = (evidence.labels as Record<string, string> | undefined) ?? {};
          for (const family of families) ensure(family, labels[family]);
        } else {
          terminal = one;
        }
        continue;
      }

      if (one.phase === "baseline") {
        baselineFact = one.fact;
        // The baseline lands while the run is still going, and carries its own metrics.
        // Taking it from here rather than waiting for the finished leaderboard means
        // the bars are coloured correctly from the moment they are drawn.
        baselineMetrics = evidence.metrics as Record<string, number> | undefined;
        continue;
      }

      const family = evidence.family as string | undefined;
      if (!family) continue;
      const lane = ensure(family, evidence.label as string | undefined);

      if (one.phase === "fit" && one.state === "started") {
        lane.state = "running";
      } else if (one.phase === "score") {
        const status = (evidence.status as string | undefined) ?? one.state;
        lane.state = status === "succeeded" ? "succeeded" : (status as LaneState);
        const metrics = evidence.metrics as Record<string, number> | undefined;
        const primary = evidence.primary_metric as string | undefined;
        if (primary) metricName = primary;
        lane.score = metrics && primary && typeof metrics[primary] === "number"
          ? metrics[primary]
          : null;
        lane.trainMs = (evidence.train_ms as number | null) ?? null;
        lane.started = (evidence.started as number | null) ?? null;
        lane.finished = (evidence.finished as number | null) ?? null;
        if (lane.state !== "succeeded") {
          lane.reason = one.fact.replace(/^.*?: /, "").slice(0, 70);
        }
      }
    }

    return {
      lanes: [...lanes.values()],
      opening,
      terminal,
      baselineFact,
      baselineMetrics,
      metricName,
      current,
    };
  }, [events]);

  const { lanes, opening, terminal, baselineFact, baselineMetrics, metricName, current } =
    view;

  if (!events.length && !job) return null;

  const metric = board?.primary_metric ?? metricName ?? "";
  const scored = lanes.filter((lane) => lane.score !== null).map((lane) => lane.score as number);
  const best = scored.length ? Math.max(...scored) : null;
  const fromBoard =
    board && metric && typeof board.baseline?.metrics?.[metric] === "number"
      ? (board.baseline.metrics[metric] as number)
      : null;
  const fromEvent =
    metric && typeof baselineMetrics?.[metric] === "number"
      ? (baselineMetrics[metric] as number)
      : null;
  const baseline = fromBoard ?? fromEvent;

  const nowRunning = lanes.filter((lane) => lane.state === "running").length;
  const done = lanes.filter(
    (lane) => lane.state !== "queued" && lane.state !== "running",
  ).length;

  // Ranked once there is a ranking, submitted order until then. Re-sorting while the
  // run is going would shuffle lanes under the reader's eye on every score.
  const ranking = new Map(
    (board?.models ?? [])
      .filter((row) => row.rank !== null)
      .map((row) => [row.family, row.rank as number]),
  );
  const ordered = terminal && ranking.size
    ? [...lanes].sort(
        (a, b) => (ranking.get(a.family) ?? 99) - (ranking.get(b.family) ?? 99),
      )
    : lanes;

  const workers = (opening?.evidence as Record<string, unknown> | undefined)?.workers as
    | number
    | undefined;
  // Only two values reach here: "celery", when the families were fitted on the
  // workers, and "cache", when a stored experiment answered the job. The fallback is
  // the fitting one because a job with no row yet is a job about to be queued.
  const backend = job?.backend ?? "celery";
  const concurrency = board?.concurrency;

  // A job served from a stored experiment fitted nothing, so there are no lanes to
  // draw and the concurrency figures on the board describe the *original* run rather
  // than this one. Drawing the usual view would report "0 families fitted on cache" and
  // attribute someone else's parallelism to a job that did a database lookup.
  if (backend === "cache") {
    const reuse = events.find((event) => event.phase === "reuse");
    return (
      <div className="panel p-4">
        <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
          <p className="text-[12px] text-muted" aria-live="polite">
            {reuse?.fact ?? terminal?.fact ?? "Looking for a stored result…"}
          </p>
          <Badge tone="info">reused</Badge>
        </div>
        {terminal ? (
          <p className="mt-2 text-[11.5px] text-faint">{terminal.fact}</p>
        ) : null}
      </div>
    );
  }

  return (
    <div className="panel space-y-3.5 p-4">
      {/* ---- the headline, live then measured ------------------------------------ */}
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <p className="text-[12px] text-muted" aria-live="polite">
          {terminal ? (
            concurrency ? (
              <>
                {lanes.length} families fitted in{" "}
                <strong className="text-text">separate worker processes</strong>, up to{" "}
                <strong className="text-text">{concurrency.max_observed_overlap}</strong> at
                the same moment — measured from their own spans, not assumed from the{" "}
                {concurrency.workers} workers configured.
              </>
            ) : (
              terminal.fact
            )
          ) : (
            <>
              <strong className="text-text tabular-nums">{nowRunning}</strong> fitting now
              {workers ? ` of at most ${workers} at a time` : ""} ·{" "}
              <span className="tabular-nums">{done}</span> of {lanes.length} finished
            </>
          )}
        </p>
        {job ? (
          <Badge tone={terminal?.state === "failed" ? "warn" : "neutral"}>
            {backend === "celery" ? "workers" : backend}
          </Badge>
        ) : null}
      </div>

      {/* ---- six lanes ----------------------------------------------------------- */}
      <ul className="space-y-0.5">
        {ordered.map((lane) => (
          <LaneRow
            key={lane.family}
            lane={lane}
            best={best}
            baseline={baseline}
            metric={metric}
            rank={terminal ? (ranking.get(lane.family) ?? null) : null}
          />
        ))}
      </ul>

      {baseline !== null ? (
        <p className="text-[11px] text-faint">
          The vertical line is the trivial baseline at {baseline.toFixed(4)} {metric}.{" "}
          {(() => {
            const short = lanes.filter(
              (lane) => lane.score !== null && lane.score <= baseline,
            ).length;
            return short === 0
              ? "Every model that finished scored above it."
              : short === lanes.length
                ? "No model reached it: none of them did better than guessing."
                : `${short} of ${lanes.length} did not reach it, and are drawn in amber — those models did no better than guessing.`;
          })()}
        </p>
      ) : null}

      {/* ---- what is happening, or what it cost ---------------------------------- */}
      {running && !terminal ? (
        <p className="text-[12px] text-muted">{current?.fact}</p>
      ) : null}

      {terminal && concurrency ? (
        <>
          <Gantt lanes={lanes} />
          <p className="text-[11px] text-faint">
            {seconds(concurrency.summed_model_ms)} of fitting done in{" "}
            {seconds(concurrency.fit_window_ms)} — {concurrency.speedup_vs_serial ?? "—"}×.
            {concurrency.overhead_ms > 0 ? (
              <>
                {" "}
                Handing the work to the workers and collecting it back added{" "}
                {seconds(concurrency.overhead_ms)} on top, which is not fitting and is
                not counted as a speedup.
              </>
            ) : null}
          </p>
        </>
      ) : null}

      {baselineFact ? <p className="text-[11px] text-faint">{baselineFact}</p> : null}

      {terminal?.state === "failed" ? (
        <p role="status" className="text-[12px] text-[var(--color-danger)]">
          {terminal.fact}
        </p>
      ) : null}
    </div>
  );
}
