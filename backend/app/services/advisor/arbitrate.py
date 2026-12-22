"""Where advice meets measurement, and measurement wins.

This module is constraint C1 made structural. The advisor has already produced a
`Proposal`; nothing in it has been believed yet. Every field is checked against the
real dataframe and against what the deterministic planner already decided, and each
check produces an `AdvisorDecision` recording what was proposed, whether it was
adopted, and — when it was not — the specific reason, naming the threshold that ruled
it out.

The reasons matter as much as the outcomes. "Rejected" with no explanation is a black
box with an extra step, and this product exists to not be one. A user who disagrees
with a rejection should be able to read which rule rejected it and go and change that
rule's value in the configuration.

The ordering is deliberate. Target first, because the task depends on it and the
columns depend on both. A rejected target makes everything downstream advisory about a
problem the user is not solving.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pandas as pd

from app import config
from app.plan import PreprocessingPlan
from app.services.advisor.prompt import Proposal
from app.services.target import describe_task

__all__ = ["AdvisorDecision", "Arbitration", "arbitrate", "INTENT_ACTIONS"]


#: What an intent would mean in the planner's own vocabulary. The advisor is never
#: allowed to name a transformer — see the system instruction — so this is the one place
#: the two vocabularies meet, and it is a lookup rather than a passthrough precisely so
#: that a model cannot reach into the action space by naming something in it.
INTENT_ACTIONS: dict[str, tuple[str, ...]] = {
    "impute": ("impute_median", "impute_mean", "impute_mode", "impute_constant"),
    "encode_low_cardinality": ("encode_onehot", "encode_binary", "encode_ordinal"),
    "encode_high_cardinality": ("encode_target", "encode_frequency"),
    "scale": ("keep",),  # scaling is a global option, not a per-column action
    "derive_datetime": ("datetime_expand",),
    "drop": ("drop",),
    "leave": ("keep", "passthrough"),
}

Outcome = Literal["adopted", "rejected", "unavailable", "agreed"]


@dataclass
class AdvisorDecision:
    """One proposal and what became of it.

    `outcome` distinguishes `adopted` — the advice changed what happens — from `agreed`,
    where the advisor said what the measurement already said. The difference is the
    whole question of whether the layer is earning its place, and collapsing the two
    would make the advisor look useful every time it was merely present.
    """

    field: str
    proposed: Any
    adopted: Any
    outcome: Outcome
    reason: str
    #: The advisor's own sentence, kept separately from our reason for the outcome.
    advisor_reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Arbitration:
    """The result: what to actually do, and the full record of how that was decided."""

    target: str
    task: str
    #: column name -> (intent, the advisor's sentence) for intents that were admissible
    column_intents: dict[str, tuple[str, str]] = field(default_factory=dict)
    #: Columns the advisor flagged. Suggestions only — nothing is dropped from here.
    flagged: dict[str, str] = field(default_factory=dict)
    narrative: str = ""
    warnings: list[str] = field(default_factory=list)
    decisions: list[AdvisorDecision] = field(default_factory=list)

    def record(self, decision: AdvisorDecision) -> None:
        self.decisions.append(decision)


def _is_classification(task: str) -> bool:
    return "classification" in task


def _kind_of(proposed_kind: str) -> str:
    """The advisor's task vocabulary mapped onto the planner's."""
    return "classification" if "classification" in proposed_kind else proposed_kind


# --------------------------------------------------------------------------------------
# 1 — the target
# --------------------------------------------------------------------------------------


def _target_rejection(frame: pd.DataFrame, column: str) -> str | None:
    """Why this column cannot be a target, or None if it can.

    The same three rules `main._check_target` enforces for a user's own choice. They are
    restated rather than imported because that function raises a `UserFacingError`
    aimed at an HTTP response, and here a failed check is an ordinary outcome that gets
    recorded and moved past, not an error.
    """
    series = frame[column]
    n_unique = int(series.nunique(dropna=True))
    if n_unique < 2:
        return (
            f"every row has the same value in {column}, so there would be nothing to "
            "predict"
        )
    if float(series.isna().mean()) > 0.5:
        return f"more than half of {column} is blank"
    if not pd.api.types.is_numeric_dtype(series) and n_unique > config.MAX_TARGET_CARDINALITY:
        return (
            f"{column} has {n_unique:,} different values, past the "
            f"MAX_TARGET_CARDINALITY limit of {config.MAX_TARGET_CARDINALITY}, so it "
            "looks like a label rather than an outcome"
        )
    return None


def _arbitrate_target(
    result: Arbitration,
    proposal: Proposal,
    frame: pd.DataFrame,
    deterministic: str,
    explicit: str | None,
) -> None:
    proposed = (proposal.target.column or "").strip()
    confidence = proposal.target.confidence
    sentence = proposal.target.reason.strip()

    def reject(reason: str) -> None:
        result.record(AdvisorDecision(
            field="target", proposed=proposed or None, adopted=deterministic,
            outcome="rejected", reason=reason, advisor_reason=sentence,
        ))

    if explicit:
        # The user said which column. Nothing outranks that, and the advisor is not
        # asked to agree with it.
        result.record(AdvisorDecision(
            field="target", proposed=proposed or None, adopted=explicit,
            outcome="rejected",
            reason="you chose this column yourself, so the advisor was not consulted "
                   "about it",
            advisor_reason=sentence,
        ))
        return

    if not proposed:
        reject("the advisor did not name a target, so the measured choice stands")
        return
    if proposed not in frame.columns:
        # The single most likely failure mode, and the reason the system instruction
        # says guessing is worse than null: a model that half-remembers a column name
        # produces something that reads plausibly and is not in the file.
        reject(f"there is no column called {proposed!r} in this file")
        return
    if confidence < config.LLM_MIN_CONFIDENCE:
        reject(
            f"the advisor was {confidence:.0%} sure, below the "
            f"LLM_MIN_CONFIDENCE floor of {config.LLM_MIN_CONFIDENCE:.0%}"
        )
        return
    blocked = _target_rejection(frame, proposed)
    if blocked:
        reject(blocked)
        return

    if proposed == deterministic:
        result.record(AdvisorDecision(
            field="target", proposed=proposed, adopted=deterministic, outcome="agreed",
            reason="the advisor picked the same column the measurement did",
            advisor_reason=sentence,
        ))
        return

    result.target = proposed
    result.record(AdvisorDecision(
        field="target", proposed=proposed, adopted=proposed, outcome="adopted",
        reason=f"accepted over the measured choice of {deterministic}, which is still "
               "one click away",
        advisor_reason=sentence,
    ))


# --------------------------------------------------------------------------------------
# 2 — the task
# --------------------------------------------------------------------------------------


def _arbitrate_task(result: Arbitration, proposal: Proposal, frame: pd.DataFrame) -> None:
    """Measured cardinality beats a model's opinion about cardinality, always.

    `describe_task` counts the distinct values in the chosen column. There is no sense
    in which an advisor that has seen a summary can know this better, so the only thing
    its answer is used for is to notice a disagreement and tell the user about it — a
    disagreement usually means the advisor and the measurement are looking at different
    columns, which is worth saying out loud.
    """
    measured = describe_task(frame[result.target])
    result.task = measured

    proposed = proposal.task.kind
    if proposed == "unsupported":
        result.record(AdvisorDecision(
            field="task", proposed=proposed, adopted=measured, outcome="rejected",
            reason=f"the advisor judged the file unsuitable for prediction; the "
                   f"measurement found {measured} in {result.target}",
            advisor_reason=proposal.task.reason.strip(),
        ))
        result.warnings.append(
            "The advisor thought this file was not suited to prediction at all. "
            f"{proposal.task.reason.strip()}"
        )
        return

    agrees = _kind_of(proposed) == ("classification" if _is_classification(measured) else "regression")
    if agrees:
        result.record(AdvisorDecision(
            field="task", proposed=proposed, adopted=measured, outcome="agreed",
            reason=f"the advisor and the measurement both read {result.target} as "
                   f"{measured}",
            advisor_reason=proposal.task.reason.strip(),
        ))
        return

    result.record(AdvisorDecision(
        field="task", proposed=proposed, adopted=measured, outcome="rejected",
        reason=f"the distinct values in {result.target} make this {measured}; a count "
               "is not something advice can overrule",
        advisor_reason=proposal.task.reason.strip(),
    ))
    result.warnings.append(
        f"The advisor read {result.target} as {proposed.replace('_', ' ')}, but counting "
        f"its values makes it {measured}. The measurement was used. If the advisor is "
        "right, the column may need cleaning before it means what you intend."
    )


# --------------------------------------------------------------------------------------
# 3 — the columns
# --------------------------------------------------------------------------------------


def _arbitrate_columns(
    result: Arbitration, proposal: Proposal, plan: PreprocessingPlan
) -> None:
    """An intent is adopted only where the planner already considered it admissible.

    `alternatives` on a `ColumnPlan` is the list of actions the deterministic planner
    judged sensible for that column, given its kind and its statistics. Requiring an
    intent to land inside that list means the advisor can re-rank options the planner
    was already willing to take, and can never introduce one it had ruled out. A
    one-hot encoder on a 4,000-category column stays impossible however confidently it
    is proposed.
    """
    for entry in proposal.columns:
        name = entry.name.strip()
        column = plan.for_column(name)
        sentence = entry.reason.strip()

        if column is None:
            result.record(AdvisorDecision(
                field=f"column:{name}", proposed=entry.intent, adopted=None,
                outcome="rejected",
                reason=f"there is no column called {name!r} in this file",
                advisor_reason=sentence,
            ))
            continue

        # A role is a flag, never a deletion. "This looks like it gives the answer away"
        # is worth raising in front of someone who knows what the column is; acting on
        # it unasked would silently discard a feature on a model's suspicion.
        if entry.role in ("drop", "leakage_risk", "identifier"):
            result.flagged[name] = sentence or f"the advisor marked this as {entry.role}"
            result.record(AdvisorDecision(
                field=f"column:{name}:role", proposed=entry.role, adopted="flagged",
                outcome="adopted",
                reason="raised for your attention; nothing was removed on this advice",
                advisor_reason=sentence,
            ))

        if column.action == "passthrough" and name == result.target:
            continue

        candidates = INTENT_ACTIONS.get(entry.intent, ())
        admissible = [a for a in candidates if a in column.alternatives or a == column.action]

        if not admissible:
            why = _why_inadmissible(entry.intent, column)
            result.record(AdvisorDecision(
                field=f"column:{name}", proposed=entry.intent, adopted=column.action,
                outcome="rejected", reason=why, advisor_reason=sentence,
            ))
            continue

        if column.action in admissible:
            result.record(AdvisorDecision(
                field=f"column:{name}", proposed=entry.intent, adopted=column.action,
                outcome="agreed",
                reason=f"the plan already does this to {name}",
                advisor_reason=sentence,
            ))
            # Still recorded on the column, so the user can see the advisor concurred.
            result.column_intents[name] = (column.action, sentence)
            continue

        chosen = admissible[0]
        result.column_intents[name] = (chosen, sentence)
        result.record(AdvisorDecision(
            field=f"column:{name}", proposed=entry.intent, adopted=chosen,
            outcome="adopted",
            reason=f"{chosen} was already on the list of things worth doing to {name}",
            advisor_reason=sentence,
        ))


def _why_inadmissible(intent: str, column: Any) -> str:
    """Name the rule that rules an intent out, so a user can go and change it.

    Quoting the configuration key by name is the point. "Rejected because it was not
    admissible" tells someone nothing; "past ONEHOT_MAX_CARDINALITY, which is 10" tells
    them where the decision lives.
    """
    unique = column.stats.get("n_unique")
    if intent == "encode_low_cardinality" and isinstance(unique, int):
        return (
            f"{column.column} has {unique:,} distinct values, past the "
            f"ONEHOT_MAX_CARDINALITY limit of {config.ONEHOT_MAX_CARDINALITY}"
        )
    if intent == "derive_datetime":
        return f"{column.column} holds {column.kind} values, not dates"
    if intent == "impute":
        return (
            f"nothing is missing from {column.column}, so there is nothing to fill"
            if not column.stats.get("n_missing")
            else f"filling is not among the options for a {column.kind} column"
        )
    return (
        f"{intent.replace('_', ' ')} is not among the actions available for "
        f"{column.column}, which holds {column.kind} values"
    )


# --------------------------------------------------------------------------------------
# 4 — the health narrative
# --------------------------------------------------------------------------------------

_DIGITS = re.compile(r"\d+(?:\.\d+)?")


def _numbers_in(text: str) -> set[str]:
    """Every number in a piece of text, normalised so 90 and 90.0 compare equal."""
    out = set()
    for match in _DIGITS.findall(text):
        try:
            out.add(f"{float(match):g}")
        except ValueError:
            continue
    return out


def _arbitrate_narrative(
    result: Arbitration, proposal: Proposal, health: dict[str, Any], frame: pd.DataFrame
) -> None:
    """Adopt the paragraph only if every number in it is one we computed.

    This is the cheapest possible hallucination guard and it is the one that matters
    here. A narrative is prose, and prose about data is almost impossible to check — but
    a *number* in that prose either appears in the health report or it does not, and
    that is a set membership test. A narrative that says a dataset is "87% complete"
    when the computed completeness is 92 has invented the one thing a reader will
    remember and quote, so the whole paragraph is discarded rather than corrected: the
    part that invented a figure is not more trustworthy in its other sentences.
    """
    text = (proposal.health_narrative or "").strip()
    if not text:
        result.record(AdvisorDecision(
            field="health_narrative", proposed=None, adopted=None,
            outcome="unavailable", reason="the advisor did not write one",
        ))
        return

    known = _numbers_in(_stringify(health))
    # Small integers are counting words — "two of your six columns" — and are not
    # claims about a measurement.
    used = {n for n in _numbers_in(text) if float(n) > 10 or "." in n}
    invented = used - known
    if invented:
        result.record(AdvisorDecision(
            field="health_narrative", proposed=text[:200], adopted=None,
            outcome="rejected",
            reason=(
                f"it contains {', '.join(sorted(invented))}, which {'is' if len(invented) == 1 else 'are'} "
                "not in the computed health report, so the whole paragraph was discarded"
            ),
        ))
        return

    columns = {str(c) for c in frame.columns}
    named = {word.strip(".,;:()'\"") for word in text.split()}
    unknown = {
        word for word in named
        if word and word not in columns and _looks_like_column(word, columns)
    }
    if unknown:
        result.record(AdvisorDecision(
            field="health_narrative", proposed=text[:200], adopted=None,
            outcome="rejected",
            reason=f"it refers to {', '.join(sorted(unknown))}, which is not a column "
                   "in this file",
        ))
        return

    result.narrative = text
    result.record(AdvisorDecision(
        field="health_narrative", proposed=text[:200], adopted=text[:200],
        outcome="adopted",
        reason="every number in it appears in the computed health report, and every "
               "column it names exists",
    ))


def _looks_like_column(word: str, columns: set[str]) -> bool:
    """Whether a word is probably meant as a column name that does not exist.

    Deliberately narrow. Catching "Embarkd" when the column is "Embarked" is worth
    something; treating every ordinary English word as a failed column reference would
    reject every narrative ever written. A word qualifies only if it is close to a real
    column name without being one — a near miss is a misremembering, which is exactly
    the failure this guards.
    """
    import difflib

    if len(word) < 4 or word.islower() and "_" not in word:
        return False
    close = difflib.get_close_matches(word, columns, n=1, cutoff=0.8)
    return bool(close)


def _stringify(value: Any) -> str:
    """Flatten a nested structure to text, so every number in it can be found."""
    import json

    return json.dumps(value, default=str)


# --------------------------------------------------------------------------------------


def arbitrate(
    proposal: Proposal,
    *,
    frame: pd.DataFrame,
    plan: PreprocessingPlan,
    deterministic_target: str,
    explicit_target: str | None = None,
    health: dict[str, Any] | None = None,
) -> Arbitration:
    """Check every proposal against the data, and return what should actually happen.

    Args:
        proposal: what the advisor said. Nothing in it is trusted.
        frame: the real dataframe, which is the authority on every question of fact.
        plan: the deterministic plan, which is the authority on what is admissible.
        deterministic_target: what `detect_target` chose. Always computed, so the UI can
            offer the revert that C5 requires.
        explicit_target: the user's own choice, if they made one. Outranks everything.
        health: the computed health report, for checking the narrative's numbers.
    """
    result = Arbitration(target=explicit_target or deterministic_target, task=plan.task)

    _arbitrate_target(result, proposal, frame, deterministic_target, explicit_target)
    _arbitrate_task(result, proposal, frame)
    _arbitrate_columns(result, proposal, plan)
    _arbitrate_narrative(result, proposal, health or {}, frame)

    # Warnings are taken verbatim and kept apart from the measured ones. A sentence
    # written by a model that sits in the same list as a sentence derived from a fitted
    # object is a sentence that will eventually be read as measured.
    for warning in proposal.warnings:
        text = warning.strip()
        if text:
            result.warnings.append(text)
    result.record(AdvisorDecision(
        field="warnings", proposed=len(proposal.warnings), adopted=len(result.warnings),
        outcome="adopted",
        reason="shown separately from the measured warnings, and attributed",
    ))

    return result
