/**
 * Stage 7 — why the winning model wins, for someone who will not read a SHAP plot.
 *
 * The honesty rules this screen inherits
 * --------------------------------------
 * The backend is careful about one thing above all: **SHAP is only called SHAP when a
 * SHAP explainer actually ran.** Shapley values and permutation importance answer
 * different questions, and the payload carries `is_shap` precisely so an interface
 * cannot print the wrong heading over the wrong numbers. This file reads `is_shap`, and
 * never `method`, when choosing words — and when it is false it says what was measured
 * instead, in the same size type, rather than in a footnote.
 *
 * It also inherits a narrower claim than people expect. These are **global** importances
 * — how much each feature moved the model's output across the sampled rows — not an
 * explanation of any one prediction. So nothing here is phrased as "why this row was
 * classified that way", because the payload cannot support it.
 *
 * What this adds over a bar chart
 * ------------------------------
 * A bar chart of `department_CSE`, `department_ECE`, `department_ME` tells a non-coder
 * nothing: those are three bars for one column of their spreadsheet, and the column they
 * actually care about is nowhere on the chart. So the features are grouped back to the
 * columns they came from, using the run's own `feature_sources` map, and the column is
 * what is ranked. The expanded features are still there, one click away, because the
 * grouping is a reading aid and not a replacement for what was measured.
 *
 * The shares are of total measured importance, which is a real quantity and is labelled
 * as such — "share of what the model looks at", never "accuracy" and never "how much
 * this causes the outcome". A column can dominate a model and cause nothing.
 */

import { useMemo, useState } from "react";
import { ChevronDown, Info, Layers, Trophy } from "lucide-react";

import type { Explanation, Leaderboard, Run } from "../api";
import { Badge } from "../components/ui";

/** One source column, with everything the model derived from it. */
interface Contribution {
  column: string;
  total: number;
  share: number;
  features: { feature: string; value: number }[];
}

function pct(value: number): string {
  if (value >= 0.1) return `${(value * 100).toFixed(0)}%`;
  if (value >= 0.01) return `${(value * 100).toFixed(1)}%`;
  return "<1%";
}

/**
 * Group the measured feature importances by the column each feature came from.
 *
 * A feature with no recorded source keeps its own name as the group. That happens for
 * anything the map does not cover, and inventing a parent for it would be worse than
 * showing it as itself.
 */
function groupBySource(
  features: { feature: string; value: number }[],
  sources: Record<string, string | null> | undefined,
): Contribution[] {
  const byColumn = new Map<string, { feature: string; value: number }[]>();

  for (const entry of features) {
    const column = sources?.[entry.feature] ?? entry.feature;
    const bucket = byColumn.get(column);
    if (bucket) bucket.push(entry);
    else byColumn.set(column, [entry]);
  }

  const totals = [...byColumn.entries()].map(([column, group]) => ({
    column,
    total: group.reduce((sum, one) => sum + Math.abs(one.value), 0),
    features: [...group].sort((a, b) => Math.abs(b.value) - Math.abs(a.value)),
  }));

  const grand = totals.reduce((sum, one) => sum + one.total, 0);
  return totals
    .map((one) => ({ ...one, share: grand > 0 ? one.total / grand : 0 }))
    .sort((a, b) => b.total - a.total);
}

/** One column's row: a bar, its share, and its features on request. */
function ContributionRow({
  entry,
  widest,
  rank,
}: {
  entry: Contribution;
  widest: number;
  rank: number;
}) {
  const [open, setOpen] = useState(false);
  const expanded = entry.features.length > 1;

  return (
    <li className="border-b border-line last:border-0">
      <button
        type="button"
        onClick={() => (expanded ? setOpen((v) => !v) : undefined)}
        aria-expanded={expanded ? open : undefined}
        className={`w-full px-1 py-2.5 text-left ${expanded ? "cursor-pointer" : "cursor-default"}`}
      >
        <div className="flex items-baseline gap-2.5">
          <span className="tnum w-4 shrink-0 text-right text-[11px] text-faint">{rank}</span>
          <span className="min-w-0 flex-1 truncate font-mono text-[12px] text-text">
            {entry.column}
          </span>
          {expanded ? (
            <span className="flex shrink-0 items-center gap-1 text-[10.5px] text-faint">
              <Layers size={10} aria-hidden />
              {entry.features.length}
              <ChevronDown
                size={11}
                className={`transition-transform ${open ? "" : "-rotate-90"}`}
                aria-hidden
              />
            </span>
          ) : null}
          <span className="tnum w-12 shrink-0 text-right text-[11.5px] font-medium text-muted">
            {pct(entry.share)}
          </span>
        </div>

        <div className="mt-1.5 ml-6.5 h-1.5 overflow-hidden rounded-full bg-sunken">
          <div
            className="h-full rounded-full bg-[var(--color-accent)] transition-[width] duration-700 ease-out"
            style={{ width: `${widest > 0 ? (entry.total / widest) * 100 : 0}%` }}
          />
        </div>
      </button>

      {open && expanded ? (
        <ul className="fade mb-2.5 ml-6.5 space-y-1">
          {entry.features.map((one) => (
            <li key={one.feature} className="flex items-baseline gap-2">
              <span className="min-w-0 flex-1 truncate font-mono text-[11px] text-faint">
                {one.feature}
              </span>
              <span className="tnum shrink-0 text-[11px] text-faint">
                {Math.abs(one.value).toPrecision(3)}
              </span>
            </li>
          ))}
        </ul>
      ) : null}
    </li>
  );
}

/**
 * Why this family rather than the next one.
 *
 * The margin over the runner-up is the thing the leaderboard does not say out loud: a
 * win by 0.001 and a win by 0.2 look identical in a sorted table, and they mean
 * completely different things about whether the choice of model matters at all.
 */
function Verdict({ board }: { board: Leaderboard }) {
  const scored = board.models.filter(
    (row) => row.status === "succeeded" && typeof row.primary_metric_value === "number",
  );
  const [winner, runnerUp] = scored;
  if (!winner) return null;

  const margin =
    runnerUp && typeof runnerUp.primary_metric_value === "number"
      ? (winner.primary_metric_value as number) - runnerUp.primary_metric_value
      : null;
  const close = margin !== null && Math.abs(margin) < 0.01;

  return (
    <div className="well p-3.5">
      <p className="flex flex-wrap items-center gap-2">
        <Trophy size={14} className="shrink-0 text-[var(--color-accent)]" aria-hidden />
        <span className="text-[13px] font-medium text-text">{winner.label}</span>
        <span className="tnum text-[12px] text-muted">
          {board.primary_metric} {(winner.primary_metric_value as number).toFixed(4)}
        </span>
        {winner.beats_baseline === false ? (
          <Badge tone="warn">does not beat guessing</Badge>
        ) : null}
      </p>

      {runnerUp && margin !== null ? (
        <p className="mt-2 text-[12.5px] leading-relaxed text-muted">
          It came {margin >= 0 ? "ahead of" : "level with"} {runnerUp.label} by{" "}
          <span className="tnum">{Math.abs(margin).toFixed(4)}</span> on{" "}
          {board.primary_metric}.{" "}
          {close
            ? "That is a very small gap — on this data the two are effectively tied, and picking either would be defensible."
            : "That is a clear gap, so the ranking is telling you something about this data rather than about chance."}
        </p>
      ) : null}

      {typeof winner.margin_over_baseline === "number" ? (
        <p className="mt-1.5 text-[12px] leading-relaxed text-faint">
          It is <span className="tnum">{winner.margin_over_baseline.toFixed(4)}</span>{" "}
          above the best trivial model on the same held-out rows — the bar a model has to
          clear to have learned anything at all.
        </p>
      ) : null}
    </div>
  );
}

export function ModelExplanation({
  explanation,
  board,
  run,
}: {
  explanation: Explanation;
  board: Leaderboard | null;
  run: Run | null;
}) {
  const contributions = useMemo(
    () => groupBySource(explanation.features ?? [], run?.feature_schema?.feature_sources),
    [explanation.features, run?.feature_schema?.feature_sources],
  );

  const widest = contributions[0]?.total ?? 0;

  /** How many columns account for most of what the model looks at. A reader's real
   *  question is "is this model reading one column or twenty", and the answer is a
   *  count, not a chart. */
  const concentration = useMemo(() => {
    let running = 0;
    let needed = 0;
    for (const entry of contributions) {
      running += entry.share;
      needed += 1;
      if (running >= 0.8) break;
    }
    return { needed, running };
  }, [contributions]);

  if (explanation.status !== "succeeded" || contributions.length === 0) {
    return (
      <div className="well p-3.5">
        <p className="text-[12.5px] leading-relaxed text-muted">
          {explanation.reason ??
            "No explanation was produced for this run. The leaderboard above still stands."}
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-3.5">
      {board ? <Verdict board={board} /> : null}

      {/* The method, stated before the numbers rather than under them. Which of the two
          things was measured changes what the numbers mean, so it cannot be a footnote. */}
      <p className="flex flex-wrap items-center gap-x-2 gap-y-1 text-[12px]">
        <Badge tone={explanation.is_shap ? "accent" : "neutral"}>
          {explanation.method_label ?? (explanation.is_shap ? "SHAP" : "Permutation importance")}
        </Badge>
        <span className="text-faint">
          {explanation.is_shap
            ? "Each feature's average contribution to this model's output."
            : "How much the score drops when each feature is shuffled — not a Shapley value."}
        </span>
      </p>

      {explanation.fallback_reason ? (
        <p className="flex gap-2 text-[11.5px] leading-relaxed text-[var(--color-warn)]">
          <Info size={12} className="mt-0.5 shrink-0" aria-hidden />
          {explanation.fallback_reason}
        </p>
      ) : null}

      <p className="text-[12.5px] leading-relaxed text-muted">
        {concentration.needed === 1 ? (
          <>
            One column —{" "}
            <span className="font-mono text-[11.5px] text-text">
              {contributions[0].column}
            </span>{" "}
            — accounts for {pct(contributions[0].share)} of everything this model looks
            at. A model leaning that hard on a single column is worth checking for
            leakage.
          </>
        ) : (
          <>
            {concentration.needed} of {contributions.length} columns account for{" "}
            {pct(concentration.running)} of what this model looks at. The rest move it
            very little.
          </>
        )}
      </p>

      <ul className="well divide-y divide-[var(--color-line)] px-3 py-1">
        {contributions.slice(0, 12).map((entry, position) => (
          <ContributionRow
            key={entry.column}
            entry={entry}
            widest={widest}
            rank={position + 1}
          />
        ))}
      </ul>

      <p className="text-[11px] leading-relaxed text-faint">
        Share of total measured importance, grouped by the column each feature came from
        — one spreadsheet column can become several features, and the count beside a row
        says how many.{" "}
        {explanation.sampled && explanation.sampling_note ? explanation.sampling_note : null}{" "}
        This says what the model <em>uses</em>, not what <em>causes</em> the outcome.
      </p>
    </div>
  );
}
