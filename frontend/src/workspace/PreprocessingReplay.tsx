/**
 * Stage 5 — a retelling of what was done to the data, for someone who does not code.
 *
 * Why a replay and not a live view
 * -------------------------------
 * `RunTheatre` already shows a run as it happens, and it is paced by the clock because
 * those stages really do take the time it shows. This is the other thing: a walkthrough
 * of a run that has already finished, paced for reading rather than by the work.
 *
 * The distinction matters enough to be visible in the interface. A screen that paces
 * finished work as though it were happening is lying about when it happened, which is
 * the one thing a glass box must not do — so this one says "replay" in its title, and
 * its controls are a play button and a step, not a progress bar.
 *
 * Everything here is from the log
 * ------------------------------
 * Every scene is built from the run's own `log.json`. Every sentence shown is the
 * server's `reason`, rendered exactly as written: these are derived from the user's
 * data, and a friendlier paraphrase written in this file would be a sentence about data
 * it has not seen. Nothing is drawn that has no record behind it, so there is no scene
 * that can be shown for a step that did not run.
 *
 * Reduced motion
 * -------------
 * `index.css` collapses the animations globally, but motion is not the only thing to
 * turn off here: the *pacing* is a kind of motion too. Under `prefers-reduced-motion`
 * this opens fully revealed and does not autoplay, so the whole story is readable at
 * once and nothing waits on a timer. No information is carried by the animation — each
 * scene's numbers and sentences are all present in the final state.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronLeft,
  ChevronRight,
  Columns3,
  FlaskConical,
  Pause,
  Play,
  Rows3,
  Scissors,
  ShieldCheck,
  SkipForward,
  Split,
  TriangleAlert,
} from "lucide-react";

import { api, type LogRecord } from "../api";
import { Badge, Button, Spinner } from "../components/ui";

/** How long each scene dwells before the next, when playing. */
const SCENE_MS = 3200;
/** How fast the column grid fills. Capped below so a wide file is not a long wait. */
const COLUMN_STEP_MS = 70;
const COLUMNS_MAX_MS = 5200;

type SceneId = "rows" | "split" | "columns" | "fit" | "checks" | "verify";

interface Scene {
  id: SceneId;
  label: string;
  icon: typeof Rows3;
  records: LogRecord[];
}

/** How a column's fate is drawn. The vocabulary is the user's: "filled in the gaps",
 *  never "imputed". Each entry is the word for what happened, not the technique. */
const FATES: Record<string, { word: string; tone: string; ring: string }> = {
  keep: { word: "used as it is", tone: "text-[var(--color-good)]", ring: "border-[color-mix(in_oklab,var(--color-good)_45%,transparent)]" },
  passthrough: { word: "the answer column", tone: "text-[var(--color-accent)]", ring: "border-[var(--color-accent)]" },
  drop: { word: "left out", tone: "text-faint", ring: "border-line" },
  impute_median: { word: "gaps filled with the middle value", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  impute_mean: { word: "gaps filled with the average", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  impute_mode: { word: "gaps filled with the commonest value", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  impute_constant: { word: "gaps filled with a fixed value", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  encode_binary: { word: "turned into 0 or 1", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  encode_onehot: { word: "split into one column per value", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  encode_ordinal: { word: "numbered", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  encode_target: { word: "replaced by its average outcome", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  encode_frequency: { word: "replaced by how often it occurs", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
  datetime_expand: { word: "split into month, weekday and hour", tone: "text-[var(--color-info)]", ring: "border-[color-mix(in_oklab,var(--color-info)_45%,transparent)]" },
};

function fateOf(record: LogRecord) {
  return (
    FATES[record.action] ?? {
      word: record.action.replace(/_/g, " "),
      tone: "text-muted",
      ring: "border-line",
    }
  );
}

function count(value: unknown): string {
  return typeof value === "number" ? value.toLocaleString() : "—";
}

/** A bar split into two labelled parts. Used for the train/held-out split, which is the
 *  one idea in this whole screen that a non-coder most needs to come away with. */
function SplitBar({ train, test }: { train: number; test: number }) {
  const total = Math.max(train + test, 1);
  return (
    <div>
      <div className="flex h-9 overflow-hidden rounded-md border border-line">
        <div
          className="flex items-center justify-center bg-[color-mix(in_oklab,var(--color-info)_22%,transparent)] transition-[width] duration-700 ease-out"
          style={{ width: `${(train / total) * 100}%` }}
        >
          <span className="tnum px-2 text-[11.5px] font-medium text-text">
            {train.toLocaleString()}
          </span>
        </div>
        <div
          className="flex items-center justify-center border-l border-line bg-[color-mix(in_oklab,var(--color-warn)_16%,transparent)] transition-[width] duration-700 ease-out"
          style={{ width: `${(test / total) * 100}%` }}
        >
          <span className="tnum px-2 text-[11.5px] font-medium text-text">
            {test.toLocaleString()}
          </span>
        </div>
      </div>
      <div className="mt-1.5 flex justify-between text-[11px] text-faint">
        <span>Learned from</span>
        <span>Kept back to test on</span>
      </div>
    </div>
  );
}

/**
 * The column grid: every column, resolving to its fate in turn.
 *
 * `revealed` is how many have resolved. The remainder are drawn, dimmed, rather than
 * absent — so the shape of the grid does not change as it fills and the reader can see
 * from the first frame how much there is.
 */
function ColumnGrid({
  records,
  revealed,
}: {
  records: LogRecord[];
  revealed: number;
}) {
  const current = records[Math.min(revealed, records.length) - 1];

  return (
    <div>
      <div className="flex flex-wrap gap-1.5">
        {records.map((record, index) => {
          const on = index < revealed;
          const fate = fateOf(record);
          const live = index === revealed - 1;
          return (
            <span
              key={`${record.seq}-${record.column}`}
              className={`rounded-md border px-2 py-1 font-mono text-[11px] transition-colors duration-300
                ${on ? `${fate.ring} ${fate.tone}` : "border-line text-faint opacity-40"}
                ${live ? "bg-[color-mix(in_oklab,var(--color-accent)_10%,transparent)]" : ""}`}
            >
              {record.column || record.step}
            </span>
          );
        })}
      </div>

      {current ? (
        <div className="well fade mt-3.5 p-3">
          <p className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
            <span className="font-mono text-[12px] text-text">{current.column}</span>
            <span className={`text-[12px] ${fateOf(current).tone}`}>
              {fateOf(current).word}
            </span>
            {current.overridden ? <Badge tone="accent">your choice</Badge> : null}
          </p>
          <p className="mt-1.5 text-[12.5px] leading-relaxed text-muted">{current.reason}</p>
        </div>
      ) : null}

      <p className="tnum mt-2.5 text-[11px] text-faint">
        {Math.min(revealed, records.length)} of {records.length} columns
      </p>
    </div>
  );
}

/** Two numbers and an arrow: how many columns went in, how many went to the model. */
function Widening({ from, to }: { from: number; to: number }) {
  return (
    <div className="flex items-center gap-4">
      <div className="well px-4 py-3 text-center">
        <p className="tnum font-display text-[26px] leading-none text-text">{from}</p>
        <p className="mt-1 text-[11px] text-faint">columns in your file</p>
      </div>
      <ChevronRight size={18} className="shrink-0 text-faint" aria-hidden />
      <div className="well border-[color-mix(in_oklab,var(--color-info)_40%,transparent)] px-4 py-3 text-center">
        <p className="tnum font-display text-[26px] leading-none text-text">{to}</p>
        <p className="mt-1 text-[11px] text-faint">numbers the model sees</p>
      </div>
    </div>
  );
}

export function PreprocessingReplay({ runId }: { runId: string }) {
  const [log, setLog] = useState<LogRecord[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Reduced motion decides the *initial* state only. Someone who turns it on has asked
  // not to be shown moving things, not to be denied the control — so Play still works
  // if they press it.
  const reduced = useRef(
    typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)").matches,
  ).current;

  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(!reduced);
  const [revealed, setRevealed] = useState(reduced ? Number.MAX_SAFE_INTEGER : 0);

  useEffect(() => {
    let live = true;
    api
      .readLog(runId)
      .then((body) => {
        if (live) setLog(body);
      })
      .catch(() =>
        live
          ? setError(
              "This run's step log is no longer stored, so there is nothing to replay.",
            )
          : undefined,
      );
    return () => {
      live = false;
    };
  }, [runId]);

  const scenes = useMemo<Scene[]>(() => {
    if (!log) return [];
    const of = (stage: string) => log.filter((entry) => entry.stage === stage);
    const built: Scene[] = [
      { id: "rows", label: "Rows", icon: Rows3, records: of("prepare") },
      { id: "split", label: "The split", icon: Split, records: of("split") },
      { id: "columns", label: "Each column", icon: Columns3, records: of("columns") },
      { id: "fit", label: "Into numbers", icon: FlaskConical, records: of("fit") },
      { id: "checks", label: "Checks", icon: ShieldCheck, records: of("checks") },
      { id: "verify", label: "Every column", icon: Check, records: of("verify") },
    ];
    // A run that dropped no rows records no `prepare` step, and a scene with no record
    // behind it must not be drawn — an empty "Rows" card would imply something happened.
    return built.filter((scene) => scene.records.length > 0);
  }, [log]);

  const scene = scenes[index];
  const columnCount = scene?.id === "columns" ? scene.records.length : 0;

  // Fill the column grid. The step is widened for a wide file so that fifty columns
  // take about the same time to watch as ten, rather than four times as long.
  useEffect(() => {
    if (!playing || scene?.id !== "columns") return;
    const step = Math.max(COLUMN_STEP_MS, COLUMNS_MAX_MS / Math.max(columnCount, 1));
    const timer = setInterval(() => {
      setRevealed((current) => {
        if (current >= columnCount) {
          clearInterval(timer);
          return current;
        }
        return current + 1;
      });
    }, step);
    return () => clearInterval(timer);
  }, [playing, scene?.id, columnCount]);

  // Advance scenes. The column scene holds until its grid has filled, so the story is
  // never cut off mid-sentence by the clock.
  useEffect(() => {
    if (!playing || scenes.length === 0) return;
    if (scene?.id === "columns" && revealed < columnCount) return;
    if (index >= scenes.length - 1) {
      const settle = setTimeout(() => setPlaying(false), SCENE_MS);
      return () => clearTimeout(settle);
    }
    const timer = setTimeout(() => setIndex((current) => current + 1), SCENE_MS);
    return () => clearTimeout(timer);
  }, [playing, index, scenes.length, scene?.id, revealed, columnCount]);

  const goto = useCallback(
    (next: number) => {
      setIndex(next);
      // Jumping to the column scene by hand shows it whole. Replaying the fill is what
      // the Play button is for, and a reader who clicked "next" wants the content.
      setRevealed(Number.MAX_SAFE_INTEGER);
      setPlaying(false);
    },
    [],
  );

  const showAll = useCallback(() => {
    setPlaying(false);
    setRevealed(Number.MAX_SAFE_INTEGER);
    setIndex(Math.max(scenes.length - 1, 0));
  }, [scenes.length]);

  if (error) {
    return <p className="px-1 py-6 text-[13px] text-muted">{error}</p>;
  }
  if (!log) {
    return (
      <p className="flex items-center gap-2 px-1 py-6 text-[13px] text-muted">
        <Spinner size={14} /> Reading the step log…
      </p>
    );
  }
  if (scenes.length === 0) {
    return (
      <p className="px-1 py-6 text-[13px] text-muted">
        This run recorded no steps, so there is nothing to replay.
      </p>
    );
  }

  const Icon = scene.icon;

  return (
    // A floor rather than a fixed height: scenes differ in length, and a box that
    // resized between them would make the controls move under the pointer. The floor is
    // the tallest ordinary scene, so nothing jumps and nothing is left mostly empty.
    <div className="flex min-h-[26rem] flex-col">
      {/* The scene rail. Clickable, so this is a document someone can read out of order
          as well as a thing that plays. */}
      <ol className="flex shrink-0 flex-wrap gap-1.5 border-b border-line px-1 pb-3">
        {scenes.map((one, position) => {
          const done = position < index;
          const here = position === index;
          return (
            <li key={one.id}>
              <button
                type="button"
                onClick={() => goto(position)}
                aria-current={here ? "step" : undefined}
                className={`rounded-md border px-2.5 py-1 text-[11.5px] transition-colors
                  ${
                    here
                      ? "border-[var(--color-accent)] text-[var(--color-accent)]"
                      : done
                        ? "border-line text-muted"
                        : "border-line text-faint"
                  }`}
              >
                {one.label}
              </button>
            </li>
          );
        })}
      </ol>

      <div className="flex-1 px-1 py-5">
        <div key={scene.id} className="rise">
          <p className="flex items-center gap-2 text-[12px] text-faint">
            <Icon size={14} aria-hidden />
            Step {index + 1} of {scenes.length}
          </p>

          <div className="mt-4">
            {scene.id === "rows" ? (
              <div className="space-y-3">
                {scene.records.map((record) => (
                  <div key={record.seq} className="well p-3.5">
                    <div className="flex items-center gap-3">
                      <Scissors size={14} className="shrink-0 text-[var(--color-warn)]" aria-hidden />
                      <p className="tnum text-[13px] text-text">
                        {count(record.before.rows)} rows → {count(record.after.rows)} rows
                      </p>
                    </div>
                    <p className="mt-2 text-[12.5px] leading-relaxed text-muted">
                      {record.reason}
                    </p>
                  </div>
                ))}
              </div>
            ) : null}

            {scene.id === "split" ? (
              <div>
                <SplitBar
                  train={Number(scene.records[0]?.after.train_rows ?? 0)}
                  test={Number(scene.records[0]?.after.test_rows ?? 0)}
                />
                <p className="mt-3.5 text-[12.5px] leading-relaxed text-muted">
                  {scene.records[0]?.reason}
                </p>
              </div>
            ) : null}

            {scene.id === "columns" ? (
              <ColumnGrid records={scene.records} revealed={revealed} />
            ) : null}

            {scene.id === "fit" ? (
              <div>
                <Widening
                  from={Number(scene.records[0]?.before.columns ?? 0)}
                  to={Number(scene.records[0]?.after.columns ?? 0)}
                />
                <p className="mt-3.5 text-[12.5px] leading-relaxed text-muted">
                  {scene.records[0]?.reason}
                </p>
              </div>
            ) : null}

            {scene.id === "checks" ? (
              <ul className="space-y-2.5">
                {scene.records.map((record) => (
                  <li key={record.seq} className="well flex gap-2.5 p-3.5">
                    {record.severity === "info" ? (
                      <Check size={14} className="mt-0.5 shrink-0 text-[var(--color-good)]" aria-hidden />
                    ) : (
                      <TriangleAlert size={14} className="mt-0.5 shrink-0 text-[var(--color-warn)]" aria-hidden />
                    )}
                    <p className="text-[12.5px] leading-relaxed text-muted">{record.reason}</p>
                  </li>
                ))}
              </ul>
            ) : null}

            {scene.id === "verify" ? (
              <div className="well flex gap-2.5 p-3.5">
                <ShieldCheck size={15} className="mt-0.5 shrink-0 text-[var(--color-good)]" aria-hidden />
                <p className="text-[12.5px] leading-relaxed text-muted">
                  {scene.records[0]?.reason}
                </p>
              </div>
            ) : null}
          </div>
        </div>
      </div>

      <div className="flex shrink-0 items-center gap-2 border-t border-line px-1 pt-3">
        <Button
          variant="secondary"
          size="sm"
          onClick={() => setPlaying((on) => !on)}
          aria-label={playing ? "Pause" : "Play"}
        >
          {playing ? <Pause size={13} /> : <Play size={13} />}
          <span className="ml-1.5">{playing ? "Pause" : "Play"}</span>
        </Button>
        <Button
          variant="ghost"
          size="sm"
          disabled={index === 0}
          onClick={() => goto(index - 1)}
          aria-label="Previous step"
        >
          <ChevronLeft size={14} />
        </Button>
        <Button
          variant="ghost"
          size="sm"
          disabled={index >= scenes.length - 1}
          onClick={() => goto(index + 1)}
          aria-label="Next step"
        >
          <ChevronRight size={14} />
        </Button>
        <div className="flex-1" />
        <Button variant="ghost" size="sm" onClick={showAll}>
          <SkipForward size={13} />
          <span className="ml-1.5">Skip to the end</span>
        </Button>
      </div>
    </div>
  );
}
