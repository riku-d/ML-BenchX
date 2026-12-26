/**
 * Stage 2-3 — choosing what to predict, before anything is prepared.
 *
 * Why this screen exists
 * ----------------------
 * The product used to open on a free-text box: type what you want to predict, and the
 * tool goes looking for a column that matches. That asks the user to supply the answer
 * before they have been shown the options, which is the wrong first question for anyone
 * who did not arrive already knowing both their data and what a prediction problem is.
 *
 * So this screen offers the questions the file can actually answer, and the user picks
 * one. Choosing becomes recognition rather than recall.
 *
 * What is measured and what is worded
 * ----------------------------------
 * Every card here is a problem the server measured from the file: the target column, the
 * kind of prediction, the class balance. None of that came from a language model, and
 * the screen never implies it did. What an advisor contributes, when there is one, is
 * the *wording* — "Predict which students will finish with a backlog" instead of
 * "Predict whether has backlog is true for each row" — and the `provenance` badge says
 * so per card. With no key the plainer wording is shown and nothing is missing.
 *
 * Nothing is preselected
 * ---------------------
 * The list is ordered, because fourteen unordered columns is not a choice either, but
 * the order is a readability device. There is no default selection and no "recommended"
 * crown: every card carries its own reason and its own caveats, and the person whose
 * data it is decides. `fit` orders the list and is never rendered as a number, because a
 * number between 0 and 1 beside a prediction problem reads as an expected accuracy, and
 * it is not one.
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Binary,
  ChevronDown,
  Hash,
  Layers,
  Sparkles,
  TriangleAlert,
} from "lucide-react";

import { ApiError, api, type Plan, type Problem, type ProblemList } from "../api";
import { Badge, Button, EmptyState, Spinner } from "../components/ui";

/** The icon and the words for each kind of prediction. The user's vocabulary, not
 *  scikit-learn's: "one of two answers", never "binary classification". */
const KINDS: Record<Problem["kind"], { icon: typeof Binary; label: string }> = {
  binary_classification: { icon: Binary, label: "One of two answers" },
  multiclass_classification: { icon: Layers, label: "One of several answers" },
  regression: { icon: Hash, label: "A number on a scale" },
};

function percent(rate: number): string {
  const text = (rate * 100).toFixed(1);
  return `${text.endsWith(".0") ? text.slice(0, -2) : text}%`;
}

/**
 * One problem, as a card the whole of which is the button.
 *
 * The entire card is the control rather than a button inside it: the card is what the
 * user is choosing between, and a small "Choose" in the corner of a large clickable
 * area is a target that misses.
 */
function ProblemCard({
  problem,
  chosen,
  disabled,
  onChoose,
}: {
  problem: Problem;
  chosen: boolean;
  disabled: boolean;
  onChoose: () => void;
}) {
  const kind = KINDS[problem.kind];
  const Icon = kind.icon;
  const lopsided = problem.balance?.imbalanced ?? false;

  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onChoose}
      aria-pressed={chosen}
      className={`card rise w-full p-4 text-left transition-colors
        disabled:cursor-not-allowed disabled:opacity-55
        ${
          chosen
            ? "border-[var(--color-accent)] bg-[color-mix(in_oklab,var(--color-accent)_7%,transparent)]"
            : "hover:border-line-strong"
        }`}
    >
      <div className="flex items-start gap-3">
        <span
          className={`mt-0.5 shrink-0 rounded-md border border-line p-1.5
            ${chosen ? "text-[var(--color-accent)]" : "text-muted"}`}
        >
          <Icon size={15} aria-hidden />
        </span>

        <div className="min-w-0 flex-1">
          <p className="text-[14px] leading-snug font-medium text-text">{problem.title}</p>

          {/* The column being predicted, in monospace — it is the user's data, and the
              type boundary is load-bearing in this product. */}
          <p className="mt-1 text-[12px] text-muted">
            <span className="text-faint">from</span>{" "}
            <span className="font-mono text-[11.5px] text-text">{problem.target}</span>
            <span className="text-faint"> · {kind.label}</span>
          </p>

          {problem.usefulness ? (
            <p className="mt-2 text-[12.5px] leading-relaxed text-muted">
              {problem.usefulness}
            </p>
          ) : null}

          <p className="mt-2 text-[12px] leading-relaxed text-faint">{problem.reason}</p>

          {problem.caveats.length > 0 ? (
            <ul className="mt-2.5 space-y-1">
              {problem.caveats.map((caveat) => (
                <li
                  key={caveat}
                  className="flex gap-1.5 text-[11.5px] leading-relaxed text-[var(--color-warn)]"
                >
                  <AlertTriangle size={12} className="mt-0.5 shrink-0" aria-hidden />
                  <span>{caveat}</span>
                </li>
              ))}
            </ul>
          ) : null}
        </div>

        <div className="flex shrink-0 flex-col items-end gap-1.5">
          {problem.provenance === "advisor" ? (
            <Badge tone="info">
              <Sparkles size={10} aria-hidden /> Worded by advisor
            </Badge>
          ) : null}
          {lopsided ? <Badge tone="warn">Lopsided</Badge> : null}
          {problem.balance && problem.kind !== "regression" ? (
            <span className="tnum text-[11px] text-faint">
              {problem.balance.n_classes} values
            </span>
          ) : (
            <span className="tnum text-[11px] text-faint">
              {problem.n_unique.toLocaleString()} values
            </span>
          )}
          {problem.missing_rate > 0 ? (
            <span className="tnum text-[11px] text-faint">
              {percent(problem.missing_rate)} blank
            </span>
          ) : null}
        </div>
      </div>
    </button>
  );
}

/** The columns that cannot be a target, with the reason for each. Collapsed, because
 *  it is reference material — but present, because a reader looking for a column that
 *  is not on the list above is owed the reason rather than left to guess. */
function Rejections({ entries }: { entries: ProblemList["not_predictable"] }) {
  const [open, setOpen] = useState(false);
  if (entries.length === 0) return null;

  return (
    <div className="mt-6">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        className="flex items-center gap-1.5 text-[12.5px] text-muted transition-colors hover:text-text"
      >
        <ChevronDown
          size={13}
          className={`transition-transform ${open ? "" : "-rotate-90"}`}
          aria-hidden
        />
        {entries.length} column{entries.length === 1 ? "" : "s"} cannot be predicted
      </button>

      {open ? (
        <ul className="fade well mt-2 divide-y divide-[var(--color-line)]">
          {entries.map((entry) => (
            <li key={entry.column} className="px-3.5 py-2.5">
              <p className="font-mono text-[11.5px] text-text">{entry.column}</p>
              <p className="mt-0.5 text-[12px] leading-relaxed text-muted">{entry.reason}</p>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}

export function ProblemChoice({
  datasetId,
  filename,
  onChosen,
  onBack,
}: {
  datasetId: string;
  filename?: string;
  /** Called once a plan exists for the chosen problem. */
  onChosen: () => void;
  onBack: () => void;
}) {
  const [list, setList] = useState<ProblemList | null>(null);
  /** A plan this dataset already has, if any. Someone reopening a file they worked on
   *  last week should not be made to answer a question they have already answered. */
  const [existing, setExisting] = useState<Plan | null>(null);
  const [loading, setLoading] = useState(true);
  const [choosing, setChoosing] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    setLoading(true);

    // Independent of the list, and allowed to fail: an existing plan is a shortcut, and
    // losing it must not cost the screen.
    api
      .readPlan(datasetId)
      .then((plan) => {
        if (live) setExisting(plan);
      })
      .catch(() => {
        if (live) setExisting(null);
      });

    api
      .problems(datasetId)
      .then((body) => {
        if (live) setList(body);
      })
      .catch((caught) => {
        if (live) {
          setError(
            caught instanceof ApiError
              ? caught.message
              : "The list of questions could not be loaded.",
          );
        }
      })
      .finally(() => {
        if (live) setLoading(false);
      });
    return () => {
      live = false;
    };
  }, [datasetId]);

  const choose = useCallback(
    async (problem: Problem) => {
      setChoosing(problem.id);
      setError(null);
      try {
        // The chosen problem becomes the plan's target. `goal` carries the title so the
        // plan screen and the exported script both say, in the user's own words, what
        // this run is for — the server stores it verbatim.
        await api.proposePlan(datasetId, problem.title, problem.target);
        onChosen();
      } catch (caught) {
        setError(
          caught instanceof ApiError
            ? caught.message
            : "That question could not be set up. Try another, or go back.",
        );
        setChoosing(null);
      }
    },
    [datasetId, onChosen],
  );

  const advisor = list?.advisor ?? null;
  const problems = useMemo(() => list?.problems ?? [], [list]);

  return (
    <div className="min-h-screen bg-void">
      <header className="flex h-12 items-center gap-3 border-b border-line px-5">
        <button
          type="button"
          onClick={onBack}
          className="text-[12.5px] text-muted transition-colors hover:text-text"
        >
          ← Datasets
        </button>
        {filename ? (
          <span className="truncate font-mono text-[11.5px] text-faint">{filename}</span>
        ) : null}
      </header>

      <main className="mx-auto max-w-[760px] px-5 py-10">
        <h1 className="font-display text-[30px] leading-tight font-semibold text-text">
          What would you like to predict?
        </h1>
        <p className="mt-2.5 max-w-[56ch] text-[14px] leading-relaxed text-muted">
          These are the questions this file can answer. Each one was checked against your
          own columns, so anything listed here can actually be run.
        </p>

        {advisor?.subject ? (
          <p className="fade mt-4 flex gap-2 text-[13px] leading-relaxed text-muted">
            <Sparkles size={14} className="mt-0.5 shrink-0 text-[var(--color-info)]" aria-hidden />
            <span>{advisor.subject}</span>
          </p>
        ) : null}

        {existing ? (
          <div className="rise card mt-6 flex flex-wrap items-center gap-x-4 gap-y-2 p-3.5">
            <div className="min-w-0 flex-1">
              <p className="text-[12.5px] text-muted">
                You already set this file up to predict{" "}
                <span className="font-mono text-[11.5px] text-text">{existing.target}</span>.
              </p>
              <p className="mt-0.5 text-[11.5px] text-faint">
                Choosing a different question below replaces that, and the old one stays in
                this file's history.
              </p>
            </div>
            <Button variant="primary" size="sm" onClick={onChosen} disabled={choosing !== null}>
              Continue with it
              <ArrowRight size={13} className="ml-1.5" aria-hidden />
            </Button>
          </div>
        ) : null}

        {error ? (
          <div
            role="alert"
            className="shake mt-5 flex gap-2.5 rounded-lg border border-[color-mix(in_oklab,var(--color-danger)_40%,transparent)] bg-[color-mix(in_oklab,var(--color-danger)_8%,transparent)] px-4 py-3"
          >
            <TriangleAlert size={15} className="mt-0.5 shrink-0 text-[var(--color-danger)]" aria-hidden />
            <p className="text-[13px] leading-relaxed text-text">{error}</p>
          </div>
        ) : null}

        {loading ? (
          <div className="mt-8 flex items-center gap-2.5 text-[13px] text-muted">
            <Spinner size={15} />
            Reading your columns to see what they could answer…
          </div>
        ) : problems.length === 0 ? (
          <div className="panel mt-8">
            <EmptyState
              title="Nothing in this file can be predicted"
              description="Every column is either a key, a constant, free text, or too empty to learn from. The list below says which, and why."
              action={
                <Button variant="secondary" onClick={onBack}>
                  Choose another file
                </Button>
              }
            />
          </div>
        ) : (
          <ul className="mt-7 space-y-2.5">
            {problems.map((problem) => (
              <li key={problem.id}>
                <ProblemCard
                  problem={problem}
                  chosen={choosing === problem.id}
                  disabled={choosing !== null}
                  onChoose={() => void choose(problem)}
                />
              </li>
            ))}
          </ul>
        )}

        {choosing ? (
          <p className="fade mt-4 flex items-center gap-2 text-[12.5px] text-muted">
            <Spinner size={13} />
            Working out how to prepare your data for that question…
            <ArrowRight size={13} className="text-faint" aria-hidden />
          </p>
        ) : null}

        {list ? <Rejections entries={list.not_predictable} /> : null}

        {/* The advisory layer's state, stated rather than implied. A reader who sees
            plainer wording than they expected should be able to find out why in one
            glance, and a reader with no key should never be left wondering whether
            something failed. */}
        {advisor?.reason ? (
          <p className="mt-6 border-t border-line pt-4 text-[11.5px] leading-relaxed text-faint">
            {advisor.reason}
          </p>
        ) : null}
      </main>
    </div>
  );
}
