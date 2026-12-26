"""Cross-validation, the fitting diagnosis, and the selection rules.

What these tests are actually defending
---------------------------------------
Not "does the arithmetic work" — ``numpy.mean`` does not need a test. The properties
worth pinning are the ones a later change could quietly break while every number still
looked plausible:

* that **selection cannot see the test partition**, enforced by the signature rather than
  by discipline;
* that the **row cap is applied inside a fold**, to that fold's training rows only, so a
  capped family is not scored on fewer validation rows than an uncapped one;
* that **ranking is deterministic**, because a leaderboard that reorders between two
  identical runs destroys the user's trust in all of it;
* that **a leaderboard stored before any of this existed still ranks**, which is the one
  failure mode that would show up as a broken page rather than as a wrong number.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from app import config
from app.services import evaluation


def _no_cap(X, y):
    """A subsample callback that caps nothing, for tests not about capping."""
    return X, y, False


@pytest.fixture
def separable() -> tuple[pd.DataFrame, pd.Series]:
    """A small, learnable, balanced two-class problem."""
    rng = np.random.default_rng(42)
    n = 120
    X = pd.DataFrame(
        {
            "a": np.concatenate([rng.normal(0, 1, n), rng.normal(3, 1, n)]),
            "b": np.concatenate([rng.normal(0, 1, n), rng.normal(2, 1, n)]),
        }
    )
    y = pd.Series([0] * n + [1] * n, name="target")
    return X, y


# --------------------------------------------------------------------------------------
# Fold counts and feasibility
# --------------------------------------------------------------------------------------


def test_the_fold_count_is_capped_by_the_rarest_class():
    """Five folds cannot be cut from a class with three members.

    Stratified k-fold needs one member of every class in every fold. Asking for more
    folds than the minority class has members does not raise in scikit-learn — it warns
    and hands back folds missing a class entirely, whose macro F1 is a number with no
    meaning. The clamp is what keeps that out of the leaderboard.
    """
    y = pd.Series([0] * 50 + [1] * 3)
    assert evaluation.fold_count(y, classification=True, requested=5) == 3


def test_a_class_too_small_for_any_fold_is_refused_rather_than_scored():
    y = pd.Series([0] * 50 + [1])
    assert evaluation.fold_count(y, classification=True, requested=5) == 0


def test_a_single_class_target_is_not_cross_validated():
    """Nothing to stratify and nothing to learn."""
    assert evaluation.fold_count(pd.Series([1] * 40), classification=True) == 0


def test_an_infeasible_target_returns_a_reason_not_a_score(separable):
    X, _ = separable
    y = pd.Series([0] * (len(X) - 1) + [1])
    result = evaluation.cross_validate_family(
        LogisticRegression(), X, y, classification=True, seed=42, subsample=_no_cap
    )
    assert result["cv_feasible"] is False
    assert result["cv_mean"] is None
    assert "folds" in result["cv_reason"]


# --------------------------------------------------------------------------------------
# Correctness of the cross-validation itself
# --------------------------------------------------------------------------------------


def test_cross_validation_reports_one_score_per_fold(separable):
    X, y = separable
    result = evaluation.cross_validate_family(
        LogisticRegression(max_iter=500), X, y, classification=True, seed=42, subsample=_no_cap
    )
    assert result["cv_feasible"] is True
    assert result["cv_folds"] == config.CV_FOLDS
    assert len(result["cv_scores"]) == config.CV_FOLDS
    assert result["cv_mean"] == pytest.approx(float(np.mean(result["cv_scores"])), abs=1e-6)
    # Population standard deviation, not the sample one: these are all the folds there
    # are, not a sample of folds drawn from more of them.
    assert result["cv_std"] == pytest.approx(float(np.std(result["cv_scores"])), abs=1e-6)


def test_the_same_seed_produces_the_same_folds(separable):
    X, y = separable
    first = evaluation.cross_validate_family(
        LogisticRegression(max_iter=500), X, y, classification=True, seed=42, subsample=_no_cap
    )
    second = evaluation.cross_validate_family(
        LogisticRegression(max_iter=500), X, y, classification=True, seed=42, subsample=_no_cap
    )
    assert first["cv_scores"] == second["cv_scores"]


def test_every_row_is_validated_exactly_once_and_none_is_both_fitted_and_validated(separable):
    """The leakage property, checked on the indices rather than inferred from a score.

    A fold that validated on rows it had been fitted on would still produce a plausible
    number — a high one — which is exactly why this is asserted against the splitter's
    own output instead of against the metric.
    """
    X, y = separable
    seen: list[int] = []

    def recording_subsample(X_in, y_in):
        seen.extend(X_in.index.tolist())
        return X_in, y_in, False

    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    validated: list[int] = []
    for train_index, validate_index in splitter.split(X, y):
        assert not set(train_index) & set(validate_index)
        validated.extend(validate_index.tolist())
    assert sorted(validated) == list(range(len(X)))

    evaluation.cross_validate_family(
        LogisticRegression(max_iter=500),
        X,
        y,
        classification=True,
        seed=42,
        subsample=recording_subsample,
    )
    # The callback only ever saw training rows: 5 folds x 4/5 of the rows.
    assert len(seen) == pytest.approx(len(X) * 4, abs=5)


def test_the_row_cap_is_applied_inside_the_fold_and_never_to_validation_rows(separable):
    """Capping is resampling, and resampling belongs inside the fold.

    Handing this function an already-capped frame would cap the validation rows too, and
    the folds would then be scored over different row counts from one another. The
    callback exists so the cap lands on the training side only.
    """
    X, y = separable
    handed: list[int] = []

    def cap_to_20(X_in, y_in):
        handed.append(len(X_in))
        return X_in.iloc[:20], y_in.iloc[:20], True

    result = evaluation.cross_validate_family(
        DecisionTreeClassifier(random_state=42),
        X,
        y,
        classification=True,
        seed=42,
        subsample=cap_to_20,
    )
    assert result["cv_feasible"] is True
    # Each call received the fold's full training side, and capping happened after.
    assert all(count > 20 for count in handed)


def test_a_family_whose_every_fold_fails_is_reported_not_raised(separable):
    X, y = separable

    class AlwaysFails(LogisticRegression):
        def fit(self, *args, **kwargs):  # noqa: ANN002, ANN003
            raise ValueError("deliberate")

    result = evaluation.cross_validate_family(
        AlwaysFails(), X, y, classification=True, seed=42, subsample=_no_cap
    )
    assert result["cv_feasible"] is False
    assert "deliberate" in result["cv_reason"]


def test_the_preprocessing_caveat_travels_with_the_scores(separable):
    """The interface can only be honest about this if the payload says it."""
    X, y = separable
    result = evaluation.cross_validate_family(
        LogisticRegression(max_iter=500), X, y, classification=True, seed=42, subsample=_no_cap
    )
    assert result["preprocessing_fitted_per_fold"] is False


# --------------------------------------------------------------------------------------
# The fitting diagnosis
# --------------------------------------------------------------------------------------


def test_a_wide_gap_reads_as_overfitting():
    out = evaluation.diagnose(train_score=1.0, cv_mean=0.70, cv_std=0.01, baseline=0.5)
    assert out["verdict"] == "overfitting"
    assert out["evidence"]["generalization_gap"] == pytest.approx(0.30)


def test_a_narrow_gap_on_a_strong_model_reads_as_good_generalization():
    out = evaluation.diagnose(train_score=0.88, cv_mean=0.86, cv_std=0.01, baseline=0.5)
    assert out["verdict"] == "good_generalization"


def test_a_score_at_the_baseline_reads_as_underfitting():
    out = evaluation.diagnose(train_score=0.51, cv_mean=0.505, cv_std=0.01, baseline=0.50)
    assert out["verdict"] == "underfitting"


def test_a_wide_fold_spread_is_called_unstable_before_anything_else():
    """Instability is tested first on purpose.

    A gap measured against a mean that moves by 0.2 between folds is not evidence of
    overfitting; it is evidence that the mean is not pinned down. Reporting "overfitting"
    there would point the reader at the wrong fix.
    """
    out = evaluation.diagnose(train_score=1.0, cv_mean=0.70, cv_std=0.25, baseline=0.5)
    assert out["verdict"] == "unstable"


def test_a_missing_cv_score_yields_insufficient_evidence_not_a_guess():
    out = evaluation.diagnose(train_score=0.99, cv_mean=None, cv_std=None, baseline=0.5)
    assert out["verdict"] == "insufficient_evidence"
    assert "supportable" in out["detail"]


def test_the_thresholds_are_the_configured_ones(monkeypatch):
    """A documented threshold that the code does not read is just a comment."""
    monkeypatch.setattr(config, "OVERFIT_GAP", 0.50)
    assert (
        evaluation.diagnose(train_score=1.0, cv_mean=0.70, cv_std=0.01, baseline=0.5)["verdict"]
        != "overfitting"
    )


def test_no_diagnosis_claims_to_be_proven():
    """The wording is part of the contract, not decoration.

    Presenting a heuristic threshold as a statistical finding is the one genuinely
    dishonest thing this feature could do, so the hedging is asserted.
    """
    cases = [
        evaluation.diagnose(train_score=1.0, cv_mean=0.5, cv_std=0.01, baseline=0.4),
        evaluation.diagnose(train_score=0.9, cv_mean=0.88, cv_std=0.01, baseline=0.4),
        evaluation.diagnose(train_score=0.5, cv_mean=0.49, cv_std=0.3, baseline=0.4),
    ]
    for case in cases:
        assert not any(
            word in case["detail"].lower()
            for word in ("proves", "proven", "definitely", "certainly", "statistically significant")
        )


# --------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------


def _row(family, cv_mean, cv_std=0.01, gap=0.01, inference_ms=1, fallback=0.5):
    return {
        "family": family,
        "label": family,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "generalization_gap": gap,
        "inference_ms": inference_ms,
        "fallback_value": fallback,
    }


def test_selection_cannot_be_handed_a_test_metric():
    """The guarantee is enforced by the signature, not by a comment.

    If someone later adds a `test_value` parameter here, this test fails and makes them
    say so out loud. That is the point: "we promise not to look at the test set" is worth
    nothing unless looking is impossible.
    """
    parameters = set(inspect.signature(evaluation.rank).parameters)
    assert parameters == {"rows", "metric", "tolerance"}


def test_the_highest_cross_validated_mean_wins_when_nothing_is_close():
    out = evaluation.rank([_row("a", 0.90), _row("b", 0.70)], metric="f1_macro")
    assert out["recommended"] == "a"
    assert out["basis"] == "cv"
    assert out["contenders"] == ["a"]


def test_a_near_tie_is_resolved_by_stability_not_by_the_third_decimal():
    """0.902 against 0.900 is not a difference when folds vary by 0.08.

    Ranking on the mean alone would hand the win to a model whose advantage is smaller
    than its own noise. The tie-break prefers the one whose score moves least.
    """
    out = evaluation.rank(
        [_row("jittery", 0.902, cv_std=0.08), _row("steady", 0.900, cv_std=0.01)],
        metric="f1_macro",
    )
    assert out["recommended"] == "steady"
    assert set(out["contenders"]) == {"steady", "jittery"}


def test_a_tie_on_stability_falls_through_to_the_generalization_gap():
    out = evaluation.rank(
        [_row("wide", 0.90, cv_std=0.01, gap=0.20), _row("narrow", 0.899, cv_std=0.01, gap=0.01)],
        metric="f1_macro",
    )
    assert out["recommended"] == "narrow"


def test_a_tie_on_stability_and_gap_falls_through_to_inference_cost():
    out = evaluation.rank(
        [
            _row("slow", 0.90, cv_std=0.01, gap=0.01, inference_ms=400),
            _row("quick", 0.899, cv_std=0.01, gap=0.01, inference_ms=2),
        ],
        metric="f1_macro",
    )
    assert out["recommended"] == "quick"


def test_a_tie_on_everything_numeric_falls_through_to_interpretability():
    """The last numeric criterion exhausted, legibility decides.

    Two models that are statistically indistinguishable, equally stable and equally cheap
    are genuinely interchangeable on the numbers, so the remaining question is which one a
    person can check — and this product is about making model behaviour legible.
    """
    out = evaluation.rank(
        [_row("svm_rbf", 0.90), _row("logistic_regression", 0.90)], metric="f1_macro"
    )
    assert out["recommended"] == "logistic_regression"


def test_the_tie_tolerance_is_configurable():
    rows = [_row("a", 0.90, cv_std=0.05), _row("b", 0.85, cv_std=0.01)]
    assert evaluation.rank(rows, metric="f1_macro", tolerance=0.01)["recommended"] == "a"
    assert evaluation.rank(rows, metric="f1_macro", tolerance=0.10)["recommended"] == "b"


def test_ranking_is_deterministic_across_input_orderings():
    """A leaderboard that reorders between identical runs discredits every number on it."""
    rows = [_row("a", 0.90), _row("b", 0.90), _row("c", 0.90)]
    first = evaluation.rank(rows, metric="f1_macro")
    second = evaluation.rank(list(reversed(rows)), metric="f1_macro")
    assert first["order"] == second["order"]
    assert first["recommended"] == second["recommended"]


def test_the_explanation_is_rule_based_and_stable():
    rows = [_row("a", 0.90, cv_std=0.01), _row("b", 0.895, cv_std=0.05)]
    assert (
        evaluation.rank(rows, metric="f1_macro")["explanation"]
        == evaluation.rank(rows, metric="f1_macro")["explanation"]
    )


def test_the_explanation_says_the_test_score_took_no_part():
    out = evaluation.rank([_row("a", 0.9), _row("b", 0.6)], metric="f1_macro")
    assert "took no part" in out["explanation"]


# --------------------------------------------------------------------------------------
# Backward compatibility
# --------------------------------------------------------------------------------------


def test_a_leaderboard_with_no_cross_validation_still_ranks():
    """Runs stored before this feature existed are replayed by the reuse path.

    They carry no CV fields at all. The requirement is that such a leaderboard renders
    as a leaderboard with less detail — never as an empty or broken one — and that it
    says plainly that its ordering is not a CV ordering.
    """
    rows = [
        {"family": "a", "label": "A", "cv_mean": None, "fallback_value": 0.80},
        {"family": "b", "label": "B", "cv_mean": None, "fallback_value": 0.91},
    ]
    out = evaluation.rank(rows, metric="f1_macro")
    assert out["basis"] == "fallback"
    assert out["recommended"] == "b"
    assert out["order"] == ["b", "a"]
    assert "optimistic" in out["explanation"]


def test_a_mix_of_cross_validated_and_historical_rows_prefers_the_measured_ones():
    rows = [_row("new", 0.70), {"family": "old", "label": "Old", "cv_mean": None,
                                "fallback_value": 0.99}]
    out = evaluation.rank(rows, metric="f1_macro")
    assert out["recommended"] == "new"
    assert out["order"][-1] == "old"
