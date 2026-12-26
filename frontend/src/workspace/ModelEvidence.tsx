/**
 * The evidence behind one leaderboard row, and behind the recommendation.
 *
 * Split out of `PlanReview.tsx` rather than added to it. That file is already the
 * longest screen in the product, and everything here answers one question — "why should
 * I believe this ranking?" — which is a different question from the one the plan table
 * answers.
 *
 * The organising idea: **the table shows the decision, the expanded row shows the
 * working.** A reader who trusts the ranking never opens a row; a reader who does not
 * can open one and find every number the decision was made from, including the ones that
 * are unflattering. Nothing here is summarised to the point where it cannot be checked.
 *
 * Two deliberate restraints.
 *
 * **Cross-validated and held-out scores are never put in the same column.** They are
 * different claims — one is "how it did on rows held out inside training", the other is
 * "how it did on rows nothing in the selection ever saw" — and a reader who conflates
 * them will believe the test score was earned by winning, which is exactly backwards.
 *
 * **The diagnosis is worded as a reading, not a result.** "Likely overfitting" and
 * "most consistent with" are chosen over "overfits". The thresholds come from
 * `app/config.py` and are documented as judgements there; presenting their output as
 * proven would be the one dishonest thing this whole feature could do.
 */

import type { Leaderboard, ModelRow } from "../api";
import { Badge } from "../components/ui";

/** Verdict to tone. `insufficient_evidence` is deliberately neutral rather than a
 *  warning: not knowing is not a fault of the model. */
const DIAGNOSIS_TONE = {
  good_generalization: "good",
  overfitting: "warn",
  underfitting: "warn",
  unstable: "warn",
  insufficient_evidence: "neutral",
} as const;

function fixed(value: number | null | undefined, places = 4): string {
  return value === null || value === undefined ? "—" : value.toFixed(places);
}

/** The diagnosis as a chip, with the full sentence on hover. */
export function DiagnosisChip({ row }: { row: ModelRow }) {
  if (!row.diagnosis) return <span className="text-faint">—</span>;
  return (
    <span title={row.diagnosis.detail}>
      <Badge tone={DIAGNOSIS_TONE[row.diagnosis.verdict] ?? "neutral"}>
        {row.diagnosis.label}
      </Badge>
    </span>
  );
}

/**
 * Every fold's score as one small bar each.
 *
 * Five numbers printed in a row are hard to compare and easy to skip; five bars show
 * the spread at a glance, which is the whole point of reporting folds separately. The
 * numbers are still there on hover, because a bar cannot be quoted.
 *
 * The scale runs from zero to one for a classification metric. It is not fitted to the
 * data's own range on purpose: auto-scaling five scores between 0.88 and 0.91 draws a
 * dramatic staircase out of a 0.03 difference, which is precisely the misreading the
 * standard deviation beside it exists to prevent.
 */
export function FoldStrip({ scores }: { scores: number[] }) {
  if (!scores.length) return <span className="text-faint text-[11px]">no folds</span>;
  return (
    <div className="flex items-end gap-[3px]" aria-hidden>
      {scores.map((score, index) => (
        <div
          key={index}
          className="w-[7px] rounded-[1px] bg-[color-mix(in_oklab,var(--color-info)_55%,transparent)]"
          style={{ height: `${Math.max(2, Math.min(1, Math.max(0, score)) * 26)}px` }}
          title={`fold ${index + 1}: ${score.toFixed(4)}`}
        />
      ))}
    </div>
  );
}

/**
 * Training score against cross-validated score, as two bars on one scale.
 *
 * The gap between the two bar lengths *is* the generalization gap — the reader sees the
 * quantity rather than being told it. This is the one visual in the feature that earns
 * its space: the number alone ("gap 0.155") means nothing without knowing what it is a
 * gap between, and two bars answer that without a sentence.
 */
export function TrainVsCv({ row }: { row: ModelRow }) {
  const train = row.train_score;
  const cv = row.cv_mean;
  if (train === null || train === undefined || cv === null || cv === undefined) {
    return <p className="text-[11px] text-faint">No cross-validated score to compare against.</p>;
  }
  const scale = (value: number) => `${Math.max(0, Math.min(1, value)) * 100}%`;
  return (
    <div className="space-y-1">
      {[
        { label: "on training rows", value: train, tone: "var(--color-muted)" },
        { label: "cross-validated", value: cv, tone: "var(--color-info)" },
      ].map((bar) => (
        <div key={bar.label} className="flex items-center gap-2">
          <span className="w-[7.5rem] shrink-0 text-[11px] text-faint">{bar.label}</span>
          <div className="h-[6px] flex-1 overflow-hidden rounded-full bg-sunken">
            <div
              className="h-full rounded-full"
              style={{ width: scale(bar.value), background: bar.tone }}
            />
          </div>
          <span className="tnum w-14 shrink-0 text-right font-mono text-[11px]">
            {fixed(bar.value)}
          </span>
        </div>
      ))}
      <p className="pt-0.5 text-[11px] text-muted">
        Gap{" "}
        <span className="tnum font-mono">{fixed(row.generalization_gap, 4)}</span>
        {". "}
        {row.generalization_gap !== null && row.generalization_gap !== undefined
          ? row.generalization_gap > 0.15
            ? "Wide enough that the training score is the less trustworthy of the two."
            : "Narrow, so the training score is not far from what held-out rows produced."
          : null}
      </p>
    </div>
  );
}

/**
 * The expanded panel under one row: everything that did not fit in the table.
 *
 * Reached by clicking the row, so the table stays readable for the reader who only wants
 * the ranking. The held-out metrics live here rather than in the table precisely because
 * they are *not* what the ranking was built from — putting them one click away from the
 * CV columns is the layout saying so.
 */
export function ModelEvidence({
  row,
  metric,
  baselineValue,
}: {
  row: ModelRow;
  metric: string;
  baselineValue: number | null;
}) {
  const classification = metric === "f1_macro";
  return (
    <div className="grid gap-4 border-t border-line/50 bg-sunken/40 p-3 sm:grid-cols-2">
      <div className="space-y-2">
        <p className="text-[11px] tracking-wide text-faint uppercase">
          Training against cross-validation
        </p>
        <TrainVsCv row={row} />
        {row.diagnosis ? (
          <p className="pt-1 text-[12px] leading-relaxed text-muted">{row.diagnosis.detail}</p>
        ) : null}
      </div>

      <div className="space-y-2">
        <p className="text-[11px] tracking-wide text-faint uppercase">
          {row.cv_folds ? `Each of the ${row.cv_folds} folds` : "Folds"}
        </p>
        {row.cv_scores?.length ? (
          <>
            <FoldStrip scores={row.cv_scores} />
            <p className="tnum font-mono text-[11px] text-muted">
              {row.cv_scores.map((one) => one.toFixed(3)).join("  ")}
            </p>
            <p className="text-[11px] text-faint">
              mean <span className="tnum font-mono">{fixed(row.cv_mean)}</span> · sd{" "}
              <span className="tnum font-mono">{fixed(row.cv_std)}</span>
              {row.cv_failed_folds ? ` · ${row.cv_failed_folds} fold(s) failed` : null}
            </p>
          </>
        ) : (
          <p className="text-[11px] text-faint">{row.cv_reason ?? "Not cross-validated."}</p>
        )}

        <div className="grid grid-cols-2 gap-x-3 gap-y-1 pt-2 text-[11px]">
          <span className="text-faint">Held-out {classification ? "accuracy" : "MAE"}</span>
          <span className="tnum text-right font-mono">
            {fixed(row.metrics?.[classification ? "accuracy" : "mae"] as number | null, 4)}
          </span>
          <span className="text-faint">Held-out {classification ? "ROC AUC" : "RMSE"}</span>
          <span className="tnum text-right font-mono">
            {fixed(row.metrics?.[classification ? "roc_auc" : "rmse"] as number | null, 4)}
          </span>
          <span className="text-faint">vs. trivial baseline</span>
          <span className="tnum text-right font-mono">
            {baselineValue === null || row.primary_metric_value === null
              ? "—"
              : `${row.primary_metric_value! - baselineValue >= 0 ? "+" : ""}${(
                  row.primary_metric_value! - baselineValue
                ).toFixed(4)}`}
          </span>
          <span className="text-faint">Rows fitted on</span>
          <span className="tnum text-right font-mono">
            {row.n_train_rows_used?.toLocaleString() ?? "—"}
          </span>
          <span className="text-faint">Fit time</span>
          <span className="tnum text-right font-mono">{row.train_ms ?? "—"} ms</span>
          <span className="text-faint">
            Prediction over {row.inference_rows?.toLocaleString() ?? "held-out"} rows
          </span>
          <span className="tnum text-right font-mono">
            {row.inference_ms === undefined ? "—" : `${row.inference_ms} ms`}
          </span>
        </div>
        {row.sampled ? (
          <p className="text-[11px] text-warn">{row.sampling_note}</p>
        ) : null}
      </div>
    </div>
  );
}

/**
 * Why this model was recommended, above the table.
 *
 * Placed before the numbers rather than after them. A reader who has already formed a
 * view from the ranking reads an explanation as a justification; a reader who meets the
 * reasoning first reads the table as evidence for it, which is the honest order given
 * that the reasoning genuinely came first.
 */
export function SelectionNote({
  board,
  recommendedLabel,
}: {
  board: Leaderboard;
  recommendedLabel: string | null;
}) {
  const selection = board.selection;
  if (!selection) return null;
  const fallback = selection.basis === "fallback";
  return (
    <div
      className={`card mt-3 space-y-1.5 p-3 ${
        fallback ? "border-[var(--color-warn-border)] bg-[var(--color-warn-surface)]" : ""
      }`}
    >
      <p className="flex flex-wrap items-center gap-2 text-[11px] tracking-wide text-faint uppercase">
        {fallback ? "Ranked without cross-validation" : "Why this model is recommended"}
        {!fallback && recommendedLabel ? (
          <Badge tone="accent">★ {recommendedLabel}</Badge>
        ) : null}
        {selection.contenders.length > 1 ? (
          <span className="text-faint normal-case">
            — {selection.contenders.length} models tied within {selection.tie_tolerance}
          </span>
        ) : null}
      </p>
      <p className="text-[12px] leading-relaxed text-muted">{selection.explanation}</p>
    </div>
  );
}
