"""Stages 5 and 6 — the guarantees the leaderboard and the explanation rest on.

Each test here pins a claim the interface makes to the user. The claims are about
honesty as much as correctness: that a score was measured on rows no transformer saw,
that a model which did not run has a reason rather than a zero, that concurrency is
measured rather than asserted, and that permutation importance is never called SHAP.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from app.config import SEED
from app.services import explainability, training


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------


def _classification(n: int = 300, features: int = 6, seed: int = 0):
    """A separable-ish binary problem, already encoded — the shape a run stores."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n, features)),
        columns=[f"f{i}" for i in range(features)],
    )
    y = pd.Series((X["f0"] + X["f1"] * 0.5 + rng.normal(0, 0.3, n) > 0).astype(int), name="y")
    return X, y


def _regression(n: int = 300, features: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        rng.normal(size=(n, features)),
        columns=[f"f{i}" for i in range(features)],
    )
    y = pd.Series(X["f0"] * 3 + X["f1"] + rng.normal(0, 0.4, n), name="y")
    return X, y


def _split(X, y, at: int = 220):
    return X.iloc[:at], y.iloc[:at], X.iloc[at:], y.iloc[at:]


def _fit_six(X_train, y_train, X_test, y_test, task, seed: int = SEED):
    """Fit all six families one after another and rank them — a job without the queue.

    Production fits *one* family per Celery worker process; nothing in the application
    fits six in one process any more, and the orchestration that spreads them lives in
    ``app.services.training_job`` where ``test_training_job.py`` tests it.

    What is left for this file is the library underneath: what a single fit produces,
    what the caps do, whether the same seed gives the same answer, and what the ranking
    says about all six together. Calling :func:`train_one` in a loop here keeps that
    subject in view and needs no broker to see it. The loop is deliberately serial — a
    pool here would be a second, untested way to run six fits, and the report would then
    describe the test instead of the product.
    """
    classification = training.is_classification(task)
    kind = "classification" if classification else "regression"
    metric = training.PRIMARY_METRIC[kind]
    estimators = training.estimators_for(classification, seed)
    clock = time.time

    started = clock()
    outcomes = {
        family: training.train_one(
            family,
            estimators[family],
            X_train,
            y_train,
            X_test,
            y_test,
            classification,
            seed,
            clock,
        )
        for family in training.FAMILIES
    }
    baseline = training.baseline_for(
        X_train, y_train, X_test, y_test, classification, metric, seed
    )

    return training.assemble_report(
        outcomes=outcomes,
        baseline=baseline,
        task=task,
        seed=seed,
        workers=1,
        duration_ms=max(int((clock() - started) * 1000), 1),
        n_train_rows=int(len(X_train)),
        n_test_rows=int(len(X_test)),
        n_features=int(X_train.shape[1]),
        executor="serial (test harness)",
    )


# --------------------------------------------------------------------------------------
# Six families, really trained
# --------------------------------------------------------------------------------------


def test_all_six_families_are_submitted_and_scored() -> None:
    """Six rows, one per family, whatever happened to each.

    The leaderboard must account for every candidate. A table that silently omits the
    family that failed lets a reader believe only five were ever considered.
    """
    X, y = _classification()
    X_train, y_train, X_test, y_test = _split(X, y)

    report = _fit_six(X_train, y_train, X_test, y_test, "binary classification")

    assert len(report.models) == 6
    assert {row["family"] for row in report.models} == set(training.FAMILIES)
    assert report.best_family is not None
    assert all(row["status"] in {"succeeded", "failed", "skipped"} for row in report.models)


def test_scores_are_measured_on_the_held_out_fold_not_the_training_fold() -> None:
    """The metric must change when the held-out rows change.

    This is the test that would fail if someone scored on `X_train` for convenience.
    Two different test folds against one training fold produce two different numbers;
    a model scored on its own training data would produce the same number twice.
    """
    X, y = _classification(n=400)
    X_train, y_train = X.iloc[:240], y.iloc[:240]

    first = _fit_six(
        X_train, y_train, X.iloc[240:320], y.iloc[240:320], "binary classification"
    )
    second = _fit_six(
        X_train, y_train, X.iloc[320:], y.iloc[320:], "binary classification"
    )

    def value(report, family):
        for row in report.models:
            if row["family"] == family and row["status"] == "succeeded":
                return row["primary_metric_value"]
        return None

    differences = [
        (value(first, f), value(second, f))
        for f in training.FAMILIES
        if value(first, f) is not None and value(second, f) is not None
    ]
    assert differences, "no family scored on either fold"
    assert any(a != b for a, b in differences), (
        "every family scored identically on two different held-out folds, which means "
        "the metric is not being measured on the held-out fold at all"
    )


def test_a_dummy_baseline_is_scored_on_the_same_fold() -> None:
    """Without it the leaderboard has a winner and no sense of whether winning meant
    anything."""
    X, y = _classification()
    X_train, y_train, X_test, y_test = _split(X, y)

    report = _fit_six(X_train, y_train, X_test, y_test, "binary classification")

    assert report.baseline["status"] == "succeeded"
    assert report.primary_metric in report.baseline["metrics"]
    winners = [r for r in report.models if r["status"] == "succeeded"]
    assert all("beats_baseline" in row for row in winners)


def test_a_target_with_no_signal_does_not_produce_six_models_that_beat_the_baseline() -> None:
    """The defect this pins was found by measuring, not by reading.

    On the project's own 10 MB fixture — whose target is ``rng.choice([0, 1])`` and so
    carries no signal whatsoever — every family scored accuracy ≈ 0.50 and ROC-AUC
    ≈ 0.50, correctly learning nothing. But ``DummyClassifier(most_frequent)`` scores
    macro-F1 0.3356, because predicting one class only is punished by a macro average.
    Against that single dummy all six "beat the baseline", and the leaderboard said so.

    The bar is now the best of several trivial strategies, and a near-chance ROC-AUC
    raises a note of its own. Either guard alone would have caught this; both are kept
    because they fail for different reasons.
    """
    rng = np.random.default_rng(7)
    X = pd.DataFrame(rng.normal(size=(600, 8)), columns=[f"f{i}" for i in range(8)])
    y = pd.Series(rng.integers(0, 2, 600), name="y")  # pure noise, by construction
    X_train, y_train, X_test, y_test = _split(X, y, at=450)

    report = _fit_six(X_train, y_train, X_test, y_test, "binary classification")

    bar = report.baseline["metrics"][report.primary_metric]
    assert report.baseline["strategy"] in training.DUMMY_STRATEGIES
    # The strongest trivial strategy must reach roughly coin-flip macro-F1, not the
    # 0.33 that `most_frequent` alone would have set.
    assert bar > 0.40, f"the baseline bar is still too weak: {bar:.4f}"

    beat = [r for r in report.models if r["status"] == "succeeded" and r.get("beats_baseline")]
    assert len(beat) < 6, (
        "every family beat the trivial baseline on a target made of pure noise, "
        f"which cannot be true — bar was {bar:.4f}"
    )

    assert any("coin flip" in note or "no signal" in note for note in report.notes), (
        f"no note warned that nothing was learned; notes were {report.notes}"
    )


def test_the_baseline_reports_every_strategy_it_tried() -> None:
    """So a reader can see which trivial model set the bar, and how far apart they were."""
    X, y = _classification()
    X_train, y_train, X_test, y_test = _split(X, y)

    report = _fit_six(X_train, y_train, X_test, y_test, "binary classification")

    assert set(report.baseline["strategies"]) == set(training.DUMMY_STRATEGIES)
    best = report.baseline["metrics"][report.primary_metric]
    for name, entry in report.baseline["strategies"].items():
        if entry["status"] == "succeeded":
            assert entry["metrics"][report.primary_metric] <= best + 1e-9, (
                f"{name} scored better than the strategy chosen as the bar"
            )


def test_regression_is_scored_with_regression_metrics() -> None:
    X, y = _regression()
    X_train, y_train, X_test, y_test = _split(X, y)

    report = _fit_six(X_train, y_train, X_test, y_test, "regression")

    assert report.primary_metric == "r2"
    succeeded = [r for r in report.models if r["status"] == "succeeded"]
    assert succeeded
    for row in succeeded:
        assert {"rmse", "mae", "r2"} <= set(row["metrics"])
        assert "accuracy" not in row["metrics"]


# --------------------------------------------------------------------------------------
# Never a fake number
# --------------------------------------------------------------------------------------


def test_a_family_that_cannot_run_carries_a_reason_and_no_score() -> None:
    """A zero would read as "tried and terrible", which is a different and untrue claim.

    Driven through the feature cap, which is the reachable way to make a family decline
    without corrupting the data underneath it.
    """
    X, y = _classification(n=120, features=40)
    X_train, y_train, X_test, y_test = _split(X, y, at=90)

    # Force the two distance/kernel families to decline.
    original = training.CAPS["svm_rbf"]["features"]
    training.CAPS["svm_rbf"]["features"] = 5
    try:
        report = _fit_six(X_train, y_train, X_test, y_test, "binary classification")
    finally:
        training.CAPS["svm_rbf"]["features"] = original

    svm = next(row for row in report.models if row["family"] == "svm_rbf")
    assert svm["status"] == "skipped"
    assert svm["primary_metric_value"] is None
    assert svm["rank"] is None
    assert svm["reason"] and "5" in svm["reason"]


def test_sampling_is_disclosed_on_every_row_that_was_sampled() -> None:
    """A leaderboard where one model saw 8,000 rows and another saw 20,000 without
    saying so is not a comparison."""
    X, y = _classification(n=400)
    X_train, y_train, X_test, y_test = _split(X, y, at=320)

    original = training.CAPS["knn"]["rows"]
    training.CAPS["knn"]["rows"] = 100
    try:
        report = _fit_six(X_train, y_train, X_test, y_test, "binary classification")
    finally:
        training.CAPS["knn"]["rows"] = original

    knn = next(row for row in report.models if row["family"] == "knn")
    assert knn["status"] == "succeeded"
    assert knn["sampled"] is True
    assert knn["n_train_rows_used"] == 100
    assert knn["n_train_rows_available"] == 320
    assert "100" in knn["sampling_note"]

    tree = next(row for row in report.models if row["family"] == "decision_tree")
    assert tree["sampled"] is False
    assert tree["n_train_rows_used"] == 320


# --------------------------------------------------------------------------------------
# Concurrency, measured
# --------------------------------------------------------------------------------------


def test_overlap_is_computed_from_the_spans_not_from_the_worker_count() -> None:
    """`_max_overlap` is the only evidence the payload offers for parallelism, so it
    has to be right about both the overlapping and the serial case."""
    assert training._max_overlap([(0.0, 1.0), (2.0, 3.0), (4.0, 5.0)]) == 1
    assert training._max_overlap([(0.0, 3.0), (1.0, 4.0), (2.0, 5.0)]) == 3
    assert training._max_overlap([(0.0, 2.0), (1.0, 3.0)]) == 2
    # Touching spans are not overlapping: one ended exactly as the next began.
    assert training._max_overlap([(0.0, 1.0), (1.0, 2.0)]) == 1
    assert training._max_overlap([]) == 0


def test_fits_that_did_not_overlap_are_reported_as_serial() -> None:
    """The payload must never claim concurrency the executor did not deliver."""
    X, y = _classification()
    X_train, y_train, X_test, y_test = _split(X, y)

    report = _fit_six(X_train, y_train, X_test, y_test, "binary classification")

    assert report.concurrency["workers"] == 1
    assert report.concurrency["max_observed_overlap"] == 1


def test_fits_that_did_overlap_are_reported_as_overlapping() -> None:
    """The product claim is parallel execution, and the report is where it is made.

    The fits really happen in six worker processes, which no in-process test can stage:
    ``test_training_job.py`` drives the job itself, and the six-process case is only
    observable against a live broker. What is testable here is the half that would lie —
    given spans that *did* overlap, the report has to say so, and has to keep the fit
    window separate from the whole job's wall clock.
    """
    now = time.time()
    outcomes = {
        family: training.Outcome(
            family=family,
            payload={"status": "succeeded", "metrics": {"f1_macro": 0.50 + index / 100}},
            # Six spans a tenth of a second apart, each a second long: all six are in
            # flight at t+0.5, which is what six workers looks like.
            started=now + index * 0.1,
            finished=now + 1.0 + index * 0.1,
        )
        for index, family in enumerate(training.FAMILIES)
    }

    report = training.assemble_report(
        outcomes=outcomes,
        baseline={"status": "skipped", "reason": "not the subject of this test"},
        task="binary classification",
        seed=0,
        workers=3,
        duration_ms=4000,
        n_train_rows=100,
        n_test_rows=50,
        n_features=6,
        executor="celery",
    )

    assert report.concurrency["max_observed_overlap"] == 6
    assert report.concurrency["threads_per_model"] == 1
    # The fit window is first-start to last-finish — 1.5s — and not the 4s job.
    assert report.concurrency["fit_window_ms"] == pytest.approx(1500, abs=50)
    assert report.concurrency["overhead_ms"] == 4000 - report.concurrency["fit_window_ms"]


# --------------------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------------------


def test_the_same_data_and_seed_produce_the_same_leaderboard() -> None:
    X, y = _classification()
    X_train, y_train, X_test, y_test = _split(X, y)

    first = _fit_six(X_train, y_train, X_test, y_test, "binary classification")
    second = _fit_six(X_train, y_train, X_test, y_test, "binary classification")

    assert first.best_family == second.best_family
    assert [r["family"] for r in first.models] == [r["family"] for r in second.models]
    assert [r["primary_metric_value"] for r in first.models] == [
        r["primary_metric_value"] for r in second.models
    ]


# --------------------------------------------------------------------------------------
# Explainability — the labelling rule
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["random_forest", "decision_tree"])
def test_a_tree_model_is_explained_with_genuine_shap(family: str) -> None:
    """When a SHAP explainer ran, and only then, the payload says SHAP."""
    if not explainability.SHAP_AVAILABLE:
        pytest.skip("shap is not installed in this environment")

    X, y = _classification()
    X_train, y_train, X_test, y_test = _split(X, y)
    model = training.estimators_for(True, 42)[family]
    model.fit(X_train, y_train)

    out = explainability.explain_model(
        model, family, "Whatever", X_test, y_test, background=X_train
    )

    assert out["status"] == "succeeded"
    assert out["is_shap"] is True
    assert out["method"] == "shap_tree"
    assert "SHAP" in out["method_label"]
    assert out["fallback_reason"] is None
    assert len(out["features"]) > 0


@pytest.mark.parametrize("family", ["svm_rbf", "knn"])
def test_a_non_tree_model_falls_back_and_is_never_labelled_shap(family: str) -> None:
    """The rule the whole module exists for: permutation importance is not SHAP, and
    no field in the payload may suggest that it is."""
    X, y = _classification(n=200)
    X_train, y_train, X_test, y_test = _split(X, y, at=150)
    model = training.estimators_for(True, 42)[family]
    model.fit(X_train, y_train)

    out = explainability.explain_model(
        model, family, "Whatever", X_test, y_test, background=X_train
    )

    assert out["status"] == "succeeded"
    assert out["is_shap"] is False
    assert out["method"] == "permutation"
    assert "not SHAP" in out["method_label"]
    assert "SHAP" not in out["method_label"].replace("not SHAP", "")
    assert out["fallback_reason"], "a fallback must say why it fell back"


def test_the_explanation_states_its_sampling() -> None:
    """PRD.md §10 asks for 1,000 rows *with the sampling stated*."""
    X, y = _classification(n=1600)
    X_train, y_train, X_test, y_test = _split(X, y, at=400)
    model = training.estimators_for(True, 42)["decision_tree"]
    model.fit(X_train, y_train)

    out = explainability.explain_model(
        model, "decision_tree", "Decision Tree", X_test, y_test, background=X_train
    )

    assert out["n_rows_available"] == 1200
    assert out["n_rows_used"] == explainability.EXPLAIN_ROWS
    assert out["sampled"] is True
    assert "1,000" in out["sampling_note"]


def test_importances_are_ranked_and_finite() -> None:
    X, y = _classification()
    X_train, y_train, X_test, y_test = _split(X, y)
    model = training.estimators_for(True, 42)["random_forest"]
    model.fit(X_train, y_train)

    out = explainability.explain_model(
        model, "random_forest", "Random Forest", X_test, y_test, background=X_train
    )
    values = [f["value"] for f in out["features"]]

    assert values == sorted(values, reverse=True)
    assert all(np.isfinite(v) for v in values)
    # f0 and f1 are the columns the label was built from; one of them should lead.
    assert out["features"][0]["feature"] in {"f0", "f1"}


# --------------------------------------------------------------------------------------
# Cross-validated selection, through the real fitting path
# --------------------------------------------------------------------------------------
#
# `test_evaluation.py` covers the rules in isolation. These cover the wiring: that a real
# fit carries the new numbers, and — the one that matters most — that the leaderboard's
# order is the cross-validated order and not the held-out one.


def test_a_real_fit_carries_its_cross_validated_scores() -> None:
    X_train, y_train, X_test, y_test = _split(*_classification())
    estimator = training.estimators_for(True, SEED)["logistic_regression"]
    outcome = training.train_one(
        "logistic_regression", estimator, X_train, y_train, X_test, y_test,
        True, SEED, time.time,
    )
    payload = outcome.payload
    assert payload["status"] == "succeeded"
    assert payload["cv_feasible"] is True
    assert len(payload["cv_scores"]) == payload["cv_folds"]
    assert payload["cv_mean"] is not None
    assert payload["train_score"] is not None
    assert payload["generalization_gap"] == pytest.approx(
        payload["train_score"] - payload["cv_mean"], abs=1e-6
    )
    assert payload["inference_ms"] >= 0
    assert payload["inference_rows"] == len(X_test)


def test_the_leaderboard_is_ordered_by_the_cross_validated_score_not_the_held_out_one():
    """The whole point of the change, asserted on a case where the two disagree.

    Two synthetic families: one wins on cross-validation, the other wins on the held-out
    partition. Ranking by the test metric — what this project used to do — puts the second
    first and spends the only unbiased estimate it has on choosing. Ranking by CV puts the
    first one first and leaves the test score free to mean what it says.
    """
    def outcome(family, cv_mean, test_value):
        return training.Outcome(
            family=family,
            started=0.0,
            finished=1.0,
            payload={
                "status": "succeeded",
                "metrics": {"f1_macro": test_value, "accuracy": test_value, "roc_auc": 0.9},
                "cv_mean": cv_mean,
                "cv_std": 0.01,
                "cv_scores": [cv_mean] * 5,
                "cv_folds": 5,
                "cv_feasible": True,
                "train_score": cv_mean + 0.01,
                "generalization_gap": 0.01,
                "inference_ms": 1,
                "n_train_rows_used": 100,
            },
        )

    report = training.assemble_report(
        outcomes={
            "logistic_regression": outcome("logistic_regression", cv_mean=0.90, test_value=0.70),
            "svm_rbf": outcome("svm_rbf", cv_mean=0.60, test_value=0.95),
        },
        baseline={"status": "succeeded", "metrics": {"f1_macro": 0.40}, "strategy": "prior"},
        task="classification",
        seed=SEED,
        workers=1,
        duration_ms=1000,
        n_train_rows=100,
        n_test_rows=25,
        n_features=4,
        executor="celery",
    )
    assert report.best_family == "logistic_regression"
    assert report.models[0]["family"] == "logistic_regression"
    assert report.models[0]["recommended"] is True
    assert report.selection["basis"] == "cv"
    # And the losing family keeps its real held-out number, which is the higher one.
    svm = next(row for row in report.models if row["family"] == "svm_rbf")
    assert svm["primary_metric_value"] == 0.95
    assert svm["recommended"] is False


def test_every_ranked_row_carries_a_diagnosis() -> None:
    X_train, y_train, X_test, y_test = _split(*_classification())
    report = _fit_six(X_train, y_train, X_test, y_test, "classification")
    for row in report.models:
        if row["status"] == "succeeded":
            assert row["diagnosis"]["verdict"] in training.evaluation.DIAGNOSES
            assert row["diagnosis"]["detail"]


def test_the_report_states_that_folds_shared_their_preprocessing() -> None:
    """The caveat is in the notes, where the interface reads caveats from."""
    X_train, y_train, X_test, y_test = _split(*_classification())
    report = _fit_six(X_train, y_train, X_test, y_test, "classification")
    assert any("separately inside each fold" in note for note in report.notes)
