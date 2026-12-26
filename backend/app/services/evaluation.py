"""Cross-validation, the fitting diagnosis, and model selection.

Why this module exists
----------------------
Before this, the leaderboard ranked six families by their score on the held-out test
partition and called the top one "best". That is the single most common way to get model
selection wrong. The test partition is the only unbiased estimate of how a model will do
on data it has never seen, and *choosing* with it spends that unbiasedness: pick the best
of six test scores and you have fitted six hypotheses to the test set, so the winner's
test score is optimistic by an amount nobody can measure after the fact.

So selection now happens entirely inside the training partition, by 5-fold stratified
cross-validation, and the test partition is scored afterwards purely to report what the
already-chosen model achieves. ``rank`` is called before any test metric is consulted,
and it is given no test metric to consult — not as a convention, but because the
function signature does not accept one.

What cross-validation here does and does not protect against
-----------------------------------------------------------
Honest statement of the boundary, because overclaiming it would be worse than not having
it. Within a fold this module refits *the estimator* and *the row cap* on that fold's
training rows only, so neither leaks. It does **not** refit the column preprocessing: in
ML-BenchX preprocessing is a separate, user-reviewed stage that writes train/test
artifacts, and by the time a family is fitted the encoders and scalers have already been
fitted on the whole training partition. Re-fitting them per fold would mean executing the
plan five times inside the training stage, which is a different architecture from the one
this product has.

The practical consequence: for plans whose steps are row-independent — one-hot encoding,
frequency encoding, dropping columns — the CV estimate is clean. For plans with steps
fitted across rows — standardisation, target encoding, mean imputation — the CV estimate
is mildly optimistic, because every fold's validation rows contributed to the statistics
those steps used. It is still a far better selection signal than the test partition, and
it costs the test partition nothing. ``preprocessing_fitted_per_fold: False`` travels in
the payload so the interface can say this rather than imply otherwise.

On thresholds
-------------
Every number the diagnosis turns on lives in ``app.config`` with a comment saying what it
means and why it has the value it has. None of them is proven; they are the points past
which a reading becomes the likeliest one. The vocabulary throughout — "likeliest
reading", "consistent with", "insufficient evidence" — is chosen so that no part of this
presents a heuristic as a statistical result.

On concurrency
--------------
Each family is fitted in its own Celery worker process, and the folds inside one family
run *serially* in that process. Five folds x six families x a thread pool each would
oversubscribe the box many times over, and the fits are already parallel at the family
level. ``threadpool_limits(1)`` wraps every fit for the same reason it does in
``training.py``: ``n_jobs=1`` does not constrain the BLAS pool underneath.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from app import config

__all__ = [
    "fold_count",
    "cross_validate_family",
    "diagnose",
    "rank",
    "INTERPRETABILITY",
    "DIAGNOSES",
]


#: How directly a fitted model of each family can be read by a person, most legible
#: first. Used only to break a tie that every numeric rule left standing, and ordered on
#: one question: how much machinery sits between the fitted object and a sentence a
#: non-specialist could check? A logistic regression is a list of signed weights. A
#: single tree is a flowchart. k-NN has no model to read but its prediction is "these
#: neighbours voted". A forest is hundreds of trees that only SHAP makes legible, boosting
#: is hundreds of *corrections* on top of each other, and an RBF kernel has no feature
#: space a person can look at. This is a product judgement, not a measurement.
INTERPRETABILITY: dict[str, int] = {
    "logistic_regression": 1,
    "linear_regression": 1,
    "ridge": 1,
    "decision_tree": 2,
    "knn": 3,
    "random_forest": 4,
    "gradient_boosting": 5,
    "svm_rbf": 6,
}

#: The verdicts ``diagnose`` can return, with the sentence the interface shows for each.
#: Kept here rather than in the frontend so that the words and the rule that produced
#: them cannot drift apart.
DIAGNOSES = {
    "good_generalization": "Generalises well",
    "overfitting": "Likely overfitting",
    "underfitting": "Likely underfitting",
    "unstable": "Unstable across folds",
    "insufficient_evidence": "Insufficient evidence",
}


def _score(y_true: Any, y_pred: Any, classification: bool) -> float:
    """The primary metric, and only the primary metric.

    Cross-validation scores one thing. Computing the full metric set per fold would
    quintuple the cost of the stage to populate numbers nothing ranks by, and a macro F1
    averaged over folds is already what the selection rule reads.
    """
    if classification:
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return float(r2_score(y_true, y_pred))


def fold_count(y: pd.Series, classification: bool, requested: int | None = None) -> int:
    """How many folds this target can actually support.

    Stratified k-fold needs at least one member of every class in every fold, so the
    ceiling is the size of the rarest class. Asking for five folds on a target whose
    minority class has three members does not raise — scikit-learn warns and produces
    folds with empty classes, whose macro F1 is a number with no meaning. Clamping here
    is what keeps that out of the report.

    Returns 0 when cross-validation is not feasible at all, which the caller turns into
    "insufficient evidence" rather than into a score.
    """
    want = int(requested or config.CV_FOLDS)
    if len(y) < config.CV_MIN_FOLDS * 2:
        return 0

    if not classification:
        return max(min(want, len(y) // 2), 0) if len(y) >= config.CV_MIN_FOLDS * 2 else 0

    counts = pd.Series(y).value_counts()
    if len(counts) < 2:
        # One class present. There is nothing to stratify and nothing to learn.
        return 0
    feasible = min(want, int(counts.min()))
    return feasible if feasible >= config.CV_MIN_FOLDS else 0


def cross_validate_family(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    classification: bool,
    seed: int,
    subsample: Callable[[pd.DataFrame, pd.Series], tuple[pd.DataFrame, pd.Series, bool]],
    clock: Callable[[], float] = time.perf_counter,
    folds: int | None = None,
) -> dict[str, Any]:
    """Cross-validate one family on the training partition.

    ``subsample`` is passed in rather than imported so that the row cap is applied to
    each fold's *training* rows and never to its validation rows — the same discipline
    the outer split follows, for the same reason. Handing this function the already
    capped frame instead would cap the validation rows too, and the folds would then be
    scored on different row counts from each other.

    Never raises. A fold that fails is recorded and the mean is taken over those that
    did not; a family where every fold fails comes back as infeasible with the reason.
    That is the same contract ``train_one`` keeps, and for the same reason: one bad
    pairing must not cost the other five their numbers.
    """
    n_folds = fold_count(y, classification, folds)
    if n_folds < config.CV_MIN_FOLDS:
        return {
            "cv_folds": 0,
            "cv_scores": [],
            "cv_mean": None,
            "cv_std": None,
            "cv_feasible": False,
            "cv_reason": (
                "Not enough rows in the rarest class to split the training data into at "
                f"least {config.CV_MIN_FOLDS} folds that all contain every class, so no "
                "cross-validated score could be measured."
            ),
            "preprocessing_fitted_per_fold": False,
        }

    splitter: Any = (
        StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        if classification
        else KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    )

    scores: list[float] = []
    failures: list[str] = []
    started = clock()
    for train_index, validate_index in splitter.split(X, y):
        X_in, y_in = X.iloc[train_index], y.iloc[train_index]
        X_out, y_out = X.iloc[validate_index], y.iloc[validate_index]
        try:
            X_in, y_in, _ = subsample(X_in, y_in)
            fold_model = clone(estimator)
            with threadpool_limits(limits=1):
                fold_model.fit(X_in, y_in)
                scores.append(_score(y_out, fold_model.predict(X_out), classification))
        except Exception as exc:  # noqa: BLE001 - a failed fold is data, not a crash
            failures.append(f"{type(exc).__name__}: {exc}"[:200])

    if not scores:
        return {
            "cv_folds": n_folds,
            "cv_scores": [],
            "cv_mean": None,
            "cv_std": None,
            "cv_feasible": False,
            "cv_reason": (
                "Every cross-validation fold failed for this model: "
                f"{failures[0] if failures else 'no reason was reported'}"
            ),
            "preprocessing_fitted_per_fold": False,
        }

    return {
        "cv_folds": n_folds,
        "cv_scores": [round(float(one), 6) for one in scores],
        "cv_mean": round(float(np.mean(scores)), 6),
        # Population standard deviation, not the sample one. These are all the folds
        # there are, not a sample drawn from a larger set of folds, so dividing by n is
        # the right denominator. With n=5 the difference is about 12%, which is enough
        # to move a model across the instability threshold.
        "cv_std": round(float(np.std(scores)), 6),
        "cv_feasible": True,
        "cv_reason": (
            f"{len(scores)} of {n_folds} folds scored."
            if len(scores) < n_folds
            else f"All {n_folds} folds scored."
        ),
        "cv_failed_folds": len(failures),
        "cv_ms": int((clock() - started) * 1000),
        #: Stated, not implied — see the module docstring. The column transformations
        #: were fitted once on the whole training partition by the preprocessing stage,
        #: so folds share them.
        "preprocessing_fitted_per_fold": False,
    }


def diagnose(
    *,
    train_score: float | None,
    cv_mean: float | None,
    cv_std: float | None,
    baseline: float | None,
) -> dict[str, Any]:
    """Name the likeliest reading of one model's train and CV scores.

    The order of the checks is itself a judgement and is worth stating. Instability is
    tested first because a large fold-to-fold spread makes every other reading
    unsafe: a generalization gap computed against a mean that moves by 0.15 between
    folds is not evidence of overfitting, it is evidence that the mean is not pinned
    down. Overfitting is tested before underfitting because a model can show both — a
    tree at 1.00 on train and at baseline on CV is memorising, and "it memorised" is the
    more actionable of the two readings.

    Returns a verdict, the sentence to show, and the numbers it was reached from, so the
    interface can show its working rather than ask to be believed.
    """
    evidence: dict[str, Any] = {
        "train_score": train_score,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "baseline": baseline,
    }

    if cv_mean is None or train_score is None:
        return {
            "verdict": "insufficient_evidence",
            "label": DIAGNOSES["insufficient_evidence"],
            "detail": (
                "Without a cross-validated score there is nothing to compare the "
                "training score against, so no statement about generalisation would be "
                "supportable."
            ),
            "evidence": evidence,
        }

    gap = round(float(train_score) - float(cv_mean), 6)
    evidence["generalization_gap"] = gap

    if cv_std is not None and cv_std > config.UNSTABLE_CV_STD:
        return {
            "verdict": "unstable",
            "label": DIAGNOSES["unstable"],
            "detail": (
                f"Fold scores vary by {cv_std:.3f} around a mean of {cv_mean:.3f}, above "
                f"the {config.UNSTABLE_CV_STD:.2f} this project treats as unstable. The "
                "score depends noticeably on which rows the model happened to see, so "
                "treat the mean as approximate and read nothing into small differences "
                "against other models."
            ),
            "evidence": evidence,
        }

    if gap > config.OVERFIT_GAP:
        return {
            "verdict": "overfitting",
            "label": DIAGNOSES["overfitting"],
            "detail": (
                f"It scores {train_score:.3f} on the rows it was fitted on but "
                f"{cv_mean:.3f} on rows held out within training — a gap of {gap:.3f}, "
                f"above the {config.OVERFIT_GAP:.2f} this project treats as a warning. "
                "That pattern is most consistent with the model having learned the "
                "training rows themselves rather than the pattern behind them."
            ),
            "evidence": evidence,
        }

    floor = (
        float(baseline) + config.UNDERFIT_BASELINE_MARGIN
        if baseline is not None
        else config.UNDERFIT_ABSOLUTE_FLOOR
    )
    if cv_mean < floor:
        against = (
            f"a trivial baseline of {baseline:.3f}"
            if baseline is not None
            else f"the {config.UNDERFIT_ABSOLUTE_FLOOR:.2f} floor this project uses when "
            "there is no baseline to compare against"
        )
        return {
            "verdict": "underfitting",
            "label": DIAGNOSES["underfitting"],
            "detail": (
                f"Its cross-validated score of {cv_mean:.3f} is not meaningfully above "
                f"{against}. The likeliest readings are that this family is too "
                "constrained for the pattern, or that the columns kept by the plan do "
                "not carry it."
            ),
            "evidence": evidence,
        }

    return {
        "verdict": "good_generalization",
        "label": DIAGNOSES["good_generalization"],
        "detail": (
            f"Training and cross-validated scores are within {gap:.3f} of each other "
            f"({train_score:.3f} against {cv_mean:.3f}), and the fold spread is "
            f"{cv_std:.3f}. Nothing in that pattern suggests the score will not hold up "
            "on data this model has not seen."
        ),
        "evidence": evidence,
    }


def _tie_break_key(row: dict[str, Any]) -> tuple[Any, ...]:
    """The documented order in which a tie is resolved, as a sort key.

    Deliberately a lexicographic sequence of independent criteria rather than a weighted
    composite. A composite — ``0.5*cv - 0.3*std - 0.2*gap`` — reads as principled and is
    not: the weights are invented, they are not comparable units, and a change in the
    third decimal place of one term can silently outvote a large difference in another.
    A lexicographic order can at least be stated in a sentence a reader can check, which
    is exactly what ``_explain`` then does.

    Order: stability, then honesty about generalisation, then cost, then legibility, then
    the family name so that the result is total and reproducible.
    """
    return (
        row.get("cv_std") if row.get("cv_std") is not None else float("inf"),
        row.get("generalization_gap") if row.get("generalization_gap") is not None else float("inf"),
        row.get("inference_ms") if row.get("inference_ms") is not None else float("inf"),
        INTERPRETABILITY.get(row["family"], 99),
        row["family"],
    )


def _explain(
    winner: dict[str, Any], contenders: list[dict[str, Any]], tolerance: float, metric: str
) -> str:
    """A deterministic sentence saying why this model was recommended.

    Rule-based and reproducible: the same leaderboard always produces the same words.
    No model generates this, which matters because an explanation of a model-selection
    decision that was itself produced by a model is not an explanation, it is a second
    thing to audit.
    """
    name = winner["label"]
    mean = winner.get("cv_mean")
    if mean is None:
        return (
            f"{name} is recommended because it was the only family to produce a usable "
            "score; nothing could be cross-validated to compare it against."
        )

    if len(contenders) == 1:
        return (
            f"{name} is recommended on cross-validated {metric} alone: it scored "
            f"{mean:.3f} on the training partition, and no other family came within "
            f"{tolerance:.2f} of it. The held-out test score below was measured after "
            "this choice was made and took no part in it."
        )

    others = [one for one in contenders if one["family"] != winner["family"]]
    beaten = ", ".join(one["label"] for one in others[:3])
    reasons: list[str] = []
    best_std = min(
        (one["cv_std"] for one in contenders if one.get("cv_std") is not None),
        default=None,
    )
    if winner.get("cv_std") is not None and best_std is not None and winner["cv_std"] <= best_std:
        reasons.append(
            f"its fold-to-fold spread is the smallest of them ({winner['cv_std']:.3f})"
        )
    if winner.get("generalization_gap") is not None:
        reasons.append(
            f"its training and cross-validated scores differ by only "
            f"{winner['generalization_gap']:.3f}"
        )
    if winner.get("inference_ms") is not None:
        reasons.append(f"it predicts in {winner['inference_ms']} ms")
    rank = INTERPRETABILITY.get(winner["family"], 99)
    if rank <= 2:
        reasons.append("and of the tied models it is the one whose decisions can be read directly")

    because = "; ".join(reasons) if reasons else "it came first in the documented tie-break order"
    return (
        f"{name} scored {mean:.3f} on cross-validated {metric}, which is within "
        f"{tolerance:.2f} of {beaten} — close enough that the difference is smaller than "
        f"the variation between folds, so the ranking alone does not separate them. It is "
        f"recommended because {because}. The held-out test score below was measured after "
        "this choice was made and took no part in it."
    )


def rank(
    rows: list[dict[str, Any]],
    *,
    metric: str,
    tolerance: float | None = None,
) -> dict[str, Any]:
    """Order the candidates and recommend one, using no test metric whatsoever.

    ``rows`` carry ``family``, ``label``, ``cv_mean``, ``cv_std``,
    ``generalization_gap`` and ``inference_ms``. There is no parameter through which a
    held-out score could reach this function, which is the point: the guarantee that
    selection never saw the test partition is enforced by the signature rather than by a
    comment asking the next person not to.

    Falls back to ``fallback_value`` ordering only where no row has a CV mean at all,
    which is what keeps leaderboards stored before this feature existed from coming back
    unranked.
    """
    tolerance = config.CV_TIE_TOLERANCE if tolerance is None else tolerance
    scored = [one for one in rows if one.get("cv_mean") is not None]

    if not scored:
        # Historical runs, or a dataset too small to cross-validate. Order by whatever
        # the caller could measure, and say plainly that this is not a CV ranking.
        ordered = sorted(
            rows,
            key=lambda one: (
                -(one.get("fallback_value") if one.get("fallback_value") is not None else -1e9),
                one["family"],
            ),
        )
        return {
            "order": [one["family"] for one in ordered],
            "recommended": ordered[0]["family"] if ordered else None,
            "basis": "fallback",
            "tie_tolerance": tolerance,
            "contenders": [],
            "explanation": (
                "No model could be cross-validated on this dataset, so these are ordered "
                "by their held-out score. That ordering chose the model using the same "
                "rows it is scored on, so read the top score as optimistic."
            ),
        }

    leader = max(one["cv_mean"] for one in scored)
    contenders = [one for one in scored if leader - one["cv_mean"] <= tolerance]
    contenders.sort(key=_tie_break_key)
    winner = contenders[0]

    rest = sorted(
        [one for one in scored if one["family"] != winner["family"]],
        key=lambda one: (-one["cv_mean"], *_tie_break_key(one)),
    )
    unscored = sorted(
        [one for one in rows if one.get("cv_mean") is None], key=lambda one: one["family"]
    )

    return {
        "order": [winner["family"], *[one["family"] for one in rest],
                  *[one["family"] for one in unscored]],
        "recommended": winner["family"],
        "basis": "cv",
        "tie_tolerance": tolerance,
        "contenders": [one["family"] for one in contenders],
        "explanation": _explain(winner, contenders, tolerance, metric),
    }
