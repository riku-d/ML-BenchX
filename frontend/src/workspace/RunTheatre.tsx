/**
 * A run, as it happens.
 *
 * Every line of this comes from a `RunProgressEvent` the server sent while the work was
 * going on. Nothing here is on a timer, nothing lights before its event has arrived, and
 * no sentence is written in this file: the `fact` strings are the server's own, the same
 * ones the step log shows afterwards.
 *
 * What the measurements forced
 * ----------------------------
 * The design this was built from imagined a column rail where each column resolves in
 * turn as the work reaches it. That is not what a run does. Measured on 36,000 rows and
 * 50 columns: all fifty column decisions are recorded in **14 ms between them**, because
 * they come from the plan the user has already reviewed and are written down in a tight
 * loop before any fitting. The time in a run is elsewhere — the fit, the post-split
 * checks, and above all hashing the output, which on that file was 1.4 seconds, longer
 * than everything else put together.
 *
 * So the rail here is a *reveal of decisions already made*, and it snaps. It is not
 * paced, because pacing it would mean showing a column being worked on after the work
 * was over — which is the one thing a glass box must not do, and the reason C7 exists.
 * What is paced is the stage strip, by the clock, because those stages really do take
 * the time it shows.
 *
 * Reduced motion
 * --------------
 * `index.css` already collapses every animation globally under
 * `prefers-reduced-motion: reduce`. Nothing here is carried by motion alone: the
 * held-out block is greyed by colour and labelled in words, each stage's state is a
 * word and a number, and every fact is text. Turning the motion off loses the sense of
 * things arriving and no information at all.
 */

import { useEffect, useMemo, useState } from "react";
import { Check, CircleDashed, Loader2, ScissorsLineDashed, TriangleAlert, X } from "lucide-react";

import type { ColumnPlan, RunPhase, RunProgressEvent } from "../api";
import { Badge, Button, Disclosure } from "../components/ui";

/** The stages of a run, in the order they happen, with what to call each one. */
const STAGES: { id: RunPhase | "columns"; label: string; blurb: string }[] = [
  { id: "repair", label: "Repair", blurb: "Rows with no answer to learn from" },
  { id: "split", label: "Split", blurb: "Hold out the test rows" },
  { id: "columns", label: "Columns", blurb: "Carry out each column's decision" },
  { id: "fit", label: "Fit", blurb: "Learn every value from the training rows" },
  { id: "check", label: "Check", blurb: "Compare the folds, and beat guessing" },
  { id: "verify", label: "Verify", blurb: "Account for every column, and hash the result" },
  { id: "assemble", label: "Artifacts", blurb: "Write what the run produced" },
];

const COLUMN_PHASES = new Set<RunPhase>(["impute", "encode", "derive", "drop", "keep"]);

/** Which stage an event belongs to. `repair` is skipped by most files and may not appear. */
function stageOf(event: RunProgressEvent): string | null {
  if (event.phase === "run") return null;
  return COLUMN_PHASES.has(event.phase) ? "columns" : event.phase;
}

function count(value: number): string {
  return value.toLocaleString();
}

/**
 * Elapsed milliseconds in the current stage, ticking, measured on this machine's clock.
 *
 * Counting real time up is the honest alternative to a percentage: it claims nothing
 * about how much is left, which is the thing nobody knows.
 *
 * Deliberately not computed from the event's own `at`. That timestamp is the server's
 * wall clock, and the browser's may be minutes from it — subtracting one from the other
 * produces a number that looks like a duration and is not one. What is wanted here is
 * "how long since this stage started, as seen from here", so the clock that starts it is
 * the one in this tab.
 */
function useElapsed(key: string | null): number {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (key === null) {
      setElapsed(0);
      return;
    }
    const start = Date.now();
    setElapsed(0);
    const id = window.setInterval(() => setElapsed(Date.now() - start), 100);
    return () => window.clearInterval(id);
  }, [key]);
  return elapsed;
}

function Seconds({ ms }: { ms: number }) {
  return <span className="tabular-nums">{(ms / 1000).toFixed(1)}s</span>;
}

// ---------------------------------------------------------------------------------
// The split — the product's central claim, made visual
// ---------------------------------------------------------------------------------

function Split({ event }: { event: RunProgressEvent | null }) {
  const after = (event?.evidence.after ?? {}) as { train_rows?: number; test_rows?: number };
  const params = (event?.evidence.params ?? {}) as { stratified?: boolean; test_size?: number };
  const train = after.train_rows ?? 0;
  const test = after.test_rows ?? 0;
  const total = train + test;

  if (!event || !total) {
    return (
      <div className="well h-[72px] animate-pulse opacity-40" aria-hidden="true" />
    );
  }

  return (
    <div className="fade well p-3">
      <div className="flex items-stretch gap-1.5 overflow-hidden rounded">
        <div
          className="flex min-w-0 flex-col justify-center rounded-l bg-[var(--color-accent)]/18
            px-3 py-2.5 ring-1 ring-[var(--color-accent)]/35"
          style={{ flexGrow: train, flexBasis: 0 }}
        >
          <span className="text-[11px] font-medium text-text">{count(train)} training rows</span>
          <span className="truncate text-[10px] text-muted">everything below is learned here</span>
        </div>
        {/* Greyed from the moment it is set aside, and it stays greyed. This is the
            argument of the product: nothing after the split is allowed to look at it. */}
        <div
          className="flex min-w-0 flex-col justify-center rounded-r bg-[var(--color-sunken)]
            px-3 py-2.5 opacity-55 ring-1 ring-[var(--color-line)]"
          style={{ flexGrow: Math.max(test, total * 0.12), flexBasis: 0 }}
        >
          <span className="flex items-center gap-1 text-[11px] font-medium text-muted">
            <ScissorsLineDashed size={11} /> {count(test)} held out
          </span>
          <span className="truncate text-[10px] text-faint">not looked at again</span>
        </div>
      </div>
      <p className="mt-2 text-[12px] leading-relaxed text-muted">{event.fact}</p>
      {params.stratified === false ? (
        <Badge tone="warn" className="mt-2">not stratified</Badge>
      ) : null}
    </div>
  );
}

// ---------------------------------------------------------------------------------
// The column rail
// ---------------------------------------------------------------------------------

const PHASE_TONE: Record<string, string> = {
  drop: "text-[var(--color-danger)]",
  encode: "text-[var(--color-accent)]",
  impute: "text-[var(--color-warn)]",
  derive: "text-[var(--color-accent)]",
  keep: "text-muted",
};

function ColumnRail({
  columns,
  resolved,
  running,
}: {
  columns: ColumnPlan[];
  resolved: Map<string, RunProgressEvent>;
  running: boolean;
}) {
  return (
    <ul className="divide-y divide-[var(--color-line)]">
      {columns.map((column) => {
        const event = resolved.get(column.column);
        const dropped = event?.phase === "drop";
        return (
          <li
            key={column.column}
            className={`flex items-baseline gap-2 py-1.5 text-[12px] transition-opacity duration-200
              ${event ? "opacity-100" : "opacity-35"} ${dropped ? "line-through decoration-[var(--color-danger)]/50" : ""}`}
          >
            <span className="w-3.5 shrink-0" aria-hidden="true">
              {event ? (
                dropped ? (
                  <X size={11} className="text-[var(--color-danger)]" />
                ) : (
                  <Check size={11} className="text-[var(--color-good)]" />
                )
              ) : (
                <CircleDashed size={11} className="text-faint" />
              )}
            </span>
            <span className="w-36 shrink-0 truncate font-medium text-text">{column.column}</span>
            <span
              className={`w-24 shrink-0 truncate text-[11px] ${
                event ? (PHASE_TONE[event.phase] ?? "text-muted") : "text-faint"
              }`}
            >
              {event ? event.phase : column.action}
            </span>
            <span className="min-w-0 flex-1 truncate text-muted">
              {event ? event.fact : running ? "waiting" : ""}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

/**
 * The facts that are not about a single column — the fit, the two post-split checks,
 * the invariant, the hash, the artifacts.
 *
 * These were streamed and then dropped on the floor in the first version of this
 * component: the rail showed column events, the split had its own block, and everything
 * else existed only for the half-second it spent in the live region. They are the steps
 * that take nearly all of a run's time, and one of them — the sanity baseline — is how
 * a reader finds out the model does no better than guessing.
 */
function StageFacts({ events }: { events: RunProgressEvent[] }) {
  if (!events.length) return null;
  return (
    <ul className="space-y-1.5">
      {events.map((event) => {
        // The run's own judgement of how much each fact matters, carried on the event.
        // Without it "the model does no better than guessing" is set in the same grey
        // as "wrote the schema artifact — 3,919 bytes", and the one thing on this panel
        // a reader must not miss reads as filler.
        const severity = String(event.evidence.severity ?? "info");
        const loud = severity === "warn" || severity === "critical";
        return (
          <li key={event.seq} className="fade flex gap-2.5 text-[12px] leading-relaxed">
            <span
              className={`w-16 shrink-0 pt-px text-right text-[10px] tracking-wide uppercase ${
                loud ? "text-[var(--color-warn)]" : "text-faint"
              }`}
            >
              {event.phase}
            </span>
            <span
              className={`min-w-0 flex-1 ${
                severity === "critical"
                  ? "text-[var(--color-danger)]"
                  : severity === "warn"
                    ? "text-text"
                    : "text-muted"
              }`}
            >
              {loud ? (
                <TriangleAlert
                  size={11}
                  className="mr-1 inline-block shrink-0 -translate-y-px text-[var(--color-warn)]"
                />
              ) : null}
              {event.fact}
            </span>
          </li>
        );
      })}
    </ul>
  );
}

// ---------------------------------------------------------------------------------
// The stage strip
// ---------------------------------------------------------------------------------

function StageStrip({
  seen,
  activeStage,
  failed,
}: {
  seen: Map<string, { count: number; last: RunProgressEvent }>;
  activeStage: string | null;
  failed: boolean;
}) {
  // Keyed by the stage itself, so the count restarts when the run moves on.
  const elapsed = useElapsed(failed ? null : activeStage);
  return (
    <ol className="grid gap-1.5 sm:grid-cols-2 lg:grid-cols-4">
      {STAGES.filter((stage) => stage.id !== "repair" || seen.has("repair")).map((stage) => {
        const done = seen.has(stage.id);
        const active = activeStage === stage.id && !failed;
        return (
          <li
            key={stage.id}
            className={`card flex items-center gap-2 px-2.5 py-2 transition-colors duration-200
              ${active ? "ring-1 ring-[var(--color-accent)]/50" : ""}
              ${done && !active ? "" : "opacity-60"}`}
            aria-current={active ? "step" : undefined}
          >
            <span className="shrink-0" aria-hidden="true">
              {active ? (
                <Loader2 size={12} className="spin text-[var(--color-accent)]" />
              ) : done ? (
                <Check size={12} className="text-[var(--color-good)]" />
              ) : (
                <CircleDashed size={12} className="text-faint" />
              )}
            </span>
            <span className="min-w-0 flex-1">
              <span className="block truncate text-[12px] font-medium text-text">{stage.label}</span>
              <span className="block truncate text-[10px] text-faint">{stage.blurb}</span>
            </span>
            {active ? (
              <span className="shrink-0 text-[11px] text-muted">
                <Seconds ms={elapsed} />
              </span>
            ) : null}
          </li>
        );
      })}
    </ol>
  );
}

// ---------------------------------------------------------------------------------

export function RunTheatre({
  events,
  columns,
  target,
  running,
}: {
  events: RunProgressEvent[];
  columns: ColumnPlan[];
  /** Named so the tally below can leave it out of the feature counts. */
  target: string;
  running: boolean;
}) {
  const [skipped, setSkipped] = useState(false);

  const view = useMemo(() => {
    const seen = new Map<string, { count: number; last: RunProgressEvent }>();
    const resolved = new Map<string, RunProgressEvent>();
    let split: RunProgressEvent | null = null;
    let fit: RunProgressEvent | null = null;
    let started: RunProgressEvent | null = null;
    let terminal: RunProgressEvent | null = null;
    let pending: RunProgressEvent | null = null;
    const stageFacts: RunProgressEvent[] = [];

    for (const event of events) {
      if (event.phase === "run") {
        if (event.state === "started") started = event;
        else terminal = event;
        continue;
      }
      const stage = stageOf(event);
      if (stage) {
        const entry = seen.get(stage);
        seen.set(stage, { count: (entry?.count ?? 0) + 1, last: event });
      }
      if (COLUMN_PHASES.has(event.phase)) resolved.set(event.subject, event);
      else if (event.phase !== "split" && event.state !== "started") stageFacts.push(event);
      if (event.phase === "split") split = event;
      if (event.phase === "fit") fit = event;
      // A `started` event with no `finished` yet is the thing currently being waited on.
      if (event.state === "started") pending = event;
      else if (pending && event.subject === pending.subject) pending = null;
    }
    return { seen, resolved, split, fit, started, terminal, pending, stageFacts };
  }, [events]);

  const { seen, resolved, split, fit, started, terminal, pending, stageFacts } = view;
  const failed = terminal?.state === "failed";
  const last = events.length ? events[events.length - 1] : null;

  // Which stage is in progress: the one a `started` event named and nothing has closed,
  // or else the stage of the most recent event while the run is still going.
  // `running` as well as `terminal`, so that a stream which dies without its terminal
  // event leaves a finished-looking strip rather than one spinning for ever on a run
  // that is long over.
  const activeStage =
    terminal || !running ? null : pending ? stageOf(pending) : last ? stageOf(last) : null;

  const shape = useMemo(() => {
    const before = (fit?.evidence.before ?? null) as { rows?: number; columns?: number } | null;
    const after = (fit?.evidence.after ?? null) as { rows?: number; columns?: number } | null;
    const startEvidence = (started?.evidence ?? {}) as { rows?: number; columns?: number };
    if (!before || !after) {
      return startEvidence.rows
        ? { rows: startEvidence.rows, from: startEvidence.columns ?? 0, to: null }
        : null;
    }
    return { rows: before.rows ?? 0, from: before.columns ?? 0, to: after.columns ?? 0 };
  }, [fit, started]);

  if (!events.length) return null;

  // The target has a fate like every other column, and it is not a kept feature. Adding
  // it to that count made this disagree with the plan header a few inches above it —
  // "8 kept" against "7 columns kept" — over the same ten columns.
  const dropped = [...resolved.values()].filter((event) => event.phase === "drop").length;
  const hasTarget = columns.some((column) => column.column === target);
  const kept = columns.length - dropped - (hasTarget ? 1 : 0);

  // Skipping ahead while the run is still going. There is no finished result to jump to
  // yet — the work is on the server and will take as long as it takes — so the honest
  // version of "show me the end" is to stop narrating and say plainly what is left. The
  // run is never cancelled, and the full record is one click away again.
  if (skipped && !terminal) {
    return (
      <div className="panel flex flex-wrap items-center justify-between gap-3 p-4">
        <span className="flex items-center gap-2 text-[12px] text-muted">
          <Loader2 size={12} className="spin text-[var(--color-accent)]" />
          Still running. The result will appear here when the server has finished.
        </span>
        <Button size="sm" variant="ghost" onClick={() => setSkipped(false)}>
          Show the steps
        </Button>
      </div>
    );
  }

  return (
    <div className="panel space-y-4 p-4">
      <StageStrip
        seen={seen}
        activeStage={activeStage}
        failed={failed}
      />

      <Split event={split} />

      {/* The narration, for a screen reader as much as for the eye. Silent once the run
          is over, because the summary below is then saying the same sentence — which it
          did twice over, one line under the other, until this stopped. */}
      <p
        aria-live="polite"
        className={`text-[12px] leading-relaxed ${
          failed ? "text-[var(--color-danger)]" : "text-muted"
        }`}
      >
        {failed ? (
          <span className="inline-flex items-center gap-1.5">
            <TriangleAlert size={12} /> {terminal?.fact}
          </span>
        ) : terminal ? null : (
          (pending ?? last)?.fact
        )}
      </p>

      <StageFacts events={stageFacts} />

      {shape ? (
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-muted">
          <span>
            <span className="text-faint">rows </span>
            <span className="tabular-nums text-text">{count(shape.rows)}</span>
          </span>
          <span>
            <span className="text-faint">columns </span>
            <span className="tabular-nums text-text">{count(shape.from)}</span>
            {shape.to !== null ? (
              <>
                <span className="text-faint"> → </span>
                <span className="tabular-nums text-[var(--color-accent)]">{count(shape.to)}</span>
              </>
            ) : null}
          </span>
          {terminal && !failed ? (
            <Badge tone="good">
              {count(columns.length)} of {count(columns.length)} columns accounted for
            </Badge>
          ) : null}
        </div>
      ) : null}

      {terminal ? (
        <Disclosure
          summary={
            `Every column's fate — ${count(kept)} kept, ${count(dropped)} dropped` +
            (hasTarget ? `, and ${target} is the target` : "")
          }
        >
          <div className="mt-2">
            <ColumnRail columns={columns} resolved={resolved} running={false} />
          </div>
        </Disclosure>
      ) : (
        <div className="max-h-72 overflow-y-auto pr-1">
          <ColumnRail columns={columns} resolved={resolved} running={running} />
        </div>
      )}

      {terminal ? (
        <p role="status" className="text-[12px] text-muted">
          {terminal.fact}
        </p>
      ) : (
        <div className="flex items-center justify-between gap-3">
          <span className="text-[11px] text-faint">
            {resolved.size} of {columns.length} columns · {events.length} steps recorded
          </span>
          {/* Jumps to the end state. It does not cancel the run — there is nothing to
              cancel; the work is already happening on the server and will finish. */}
          <Button size="sm" variant="ghost" onClick={() => setSkipped(true)}>
            Show the finished result
          </Button>
        </div>
      )}
    </div>
  );
}
