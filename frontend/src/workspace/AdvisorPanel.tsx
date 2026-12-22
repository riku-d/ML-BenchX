/**
 * What the advisory layer contributed, and what was done with every word of it.
 *
 * The panel exists because of a rule this product is built on: a reader must be able
 * to tell which decisions were measured from their own file and which came from a
 * model. That is not served by a badge saying "AI" — it is served by showing each
 * proposal next to its outcome and the reason for that outcome, including the
 * rejections, which are the more interesting half.
 *
 * Rejections are shown as prominently as adoptions, deliberately. A layer that only
 * displayed its successes would be advertising; the rejected proposals are the
 * evidence that arbitration is real, and the reason naming the threshold that blocked
 * one is how a reader finds where that decision lives.
 *
 * When the advisor is off, unavailable, or failed, this renders a single sentence
 * saying every decision was measured — because that is the useful thing to know, and
 * three different ways of being absent are one state from the reader's side.
 */

import { useState } from "react";
import { Check, Info, MinusCircle, Sparkles, Undo2 } from "lucide-react";

import type { AdvisorBlock, AdvisorDecision } from "../api";
import { Badge, Button } from "../components/ui";

/** The advisor's two kinds of success. `agreed` changed nothing and must not be
 *  dressed up as a contribution. */
function Outcome({ outcome }: { outcome: AdvisorDecision["outcome"] }) {
  if (outcome === "adopted") {
    return (
      <span className="inline-flex items-center gap-1 text-[var(--color-good)]">
        <Check size={11} /> used
      </span>
    );
  }
  if (outcome === "agreed") {
    return (
      <span className="inline-flex items-center gap-1 text-muted">
        <Check size={11} /> agreed
      </span>
    );
  }
  if (outcome === "rejected") {
    return (
      <span className="inline-flex items-center gap-1 text-[var(--color-warn)]">
        <MinusCircle size={11} /> not used
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 text-faint">
      <Info size={11} /> none
    </span>
  );
}

function label(field: string): string {
  if (field.startsWith("column:")) {
    const [, name, part] = field.split(":");
    return part === "role" ? `${name} (flagged)` : name;
  }
  return (
    { target: "Target column", task: "Problem type", health_narrative: "Health summary",
      warnings: "Warnings" }[field] ?? field
  );
}

export function AdvisorPanel({
  advisor,
  onDismiss,
  busy = false,
}: {
  advisor: AdvisorBlock | null;
  /** Go back to the measured target. Absent when there is nothing to go back from. */
  onDismiss?: () => void;
  busy?: boolean;
}) {
  const [open, setOpen] = useState(false);

  if (!advisor) return null;

  if (!advisor.used) {
    return (
      <p className="flex items-start gap-2 text-[11px] text-faint">
        <Info size={12} className="mt-px shrink-0" />
        <span>
          {advisor.reason ||
            "Every decision on this screen was measured from your file."}
        </span>
      </p>
    );
  }

  const decisions = advisor.decisions ?? [];
  const used = decisions.filter((d) => d.outcome === "adopted").length;
  const refused = decisions.filter((d) => d.outcome === "rejected").length;
  const target = advisor.target;
  const movedTarget =
    target && target.adopted !== target.deterministic ? target : null;

  return (
    <div className="panel space-y-3 p-4">
      <div className="flex flex-wrap items-start justify-between gap-x-4 gap-y-2">
        <p className="flex items-start gap-2 text-[12px] text-muted">
          <Sparkles size={13} className="mt-px shrink-0 text-[var(--color-accent)]" />
          <span>
            An advisory model was asked about this file and made{" "}
            <strong className="text-text tabular-nums">{decisions.length}</strong>{" "}
            {decisions.length === 1 ? "suggestion" : "suggestions"}.{" "}
            <strong className="text-text tabular-nums">{used}</strong> changed the plan;{" "}
            <strong className="text-text tabular-nums">{refused}</strong> did not survive
            being checked against your data. It was sent column statistics only — no row
            of your file left this machine.
          </span>
        </p>
        <div className="flex shrink-0 items-center gap-2">
          {advisor.cached ? <Badge tone="neutral">reused</Badge> : null}
          <button
            type="button"
            onClick={() => setOpen((v) => !v)}
            className="text-[11px] text-muted underline-offset-2 hover:text-accent hover:underline"
            aria-expanded={open}
          >
            {open ? "Hide every suggestion" : "See every suggestion"}
          </button>
        </div>
      </div>

      {/* The target is the one proposal worth surfacing without being asked: it decides
          what the whole plan is about, so a reader who disagrees needs it in front of
          them rather than behind a disclosure. */}
      {movedTarget ? (
        <div className="flex flex-wrap items-center gap-x-3 gap-y-2 rounded border
          border-[var(--color-border)] bg-[var(--color-sunken)] px-3 py-2">
          <p className="text-[12px] text-muted">
            The target was changed to{" "}
            <strong className="font-mono text-text">{movedTarget.adopted}</strong>.
            Measuring your file alone would have chosen{" "}
            <strong className="font-mono text-text">{movedTarget.deterministic}</strong>.
          </p>
          {onDismiss ? (
            <Button variant="ghost" onClick={onDismiss} disabled={busy}>
              <Undo2 size={12} /> Use {movedTarget.deterministic} instead
            </Button>
          ) : null}
        </div>
      ) : null}

      {advisor.narrative ? (
        <p className="text-[12px] text-muted">
          {advisor.narrative}{" "}
          <span className="text-faint">
            — written by the advisor, and kept only because every number in it is one
            this tool computed.
          </span>
        </p>
      ) : null}

      {advisor.warnings.length ? (
        <ul className="space-y-1">
          {advisor.warnings.map((warning) => (
            <li key={warning} className="flex items-start gap-2 text-[11px] text-muted">
              <Sparkles size={11} className="mt-0.5 shrink-0 text-[var(--color-warn)]" />
              <span>
                {warning}{" "}
                <span className="text-faint">(the advisor's words, not a measurement)</span>
              </span>
            </li>
          ))}
        </ul>
      ) : null}

      {open ? (
        <ul className="space-y-1.5 border-t border-[var(--color-border)] pt-3">
          {decisions.map((decision, index) => (
            <li
              key={`${decision.field}-${index}`}
              className="grid grid-cols-[8.5rem_5rem_1fr] items-start gap-2 text-[11px]"
            >
              <span className="truncate font-mono text-muted" title={decision.field}>
                {label(decision.field)}
              </span>
              <Outcome outcome={decision.outcome} />
              <span className="text-faint">
                {decision.advisor_reason ? (
                  <span className="text-muted">“{decision.advisor_reason}” </span>
                ) : null}
                {decision.reason}
              </span>
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  );
}
