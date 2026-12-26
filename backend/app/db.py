"""Database models and session handling — SQLAlchemy 2.x on SQLite.

Nine tables, one per thing the app produces. The first four record what the glass-box
engine did to a dataset; three more (``workspaces``, ``compilations``, ``history``)
record what the user is doing with it interactively; and two (``plans``, ``runs``)
record the spec's reviewable plan and the durable, versioned execution of it.

``datasets``
    One uploaded file. The bytes themselves live in storage; this row records what it
    was, where it went, and what reading it cost.
``profiles``
    What we measured about a dataset. One per dataset, rewritten if it is re-profiled.
``preprocessing_runs``
    One execution of the pipeline against a dataset, with the options it was given and
    the key of the fitted pipeline it produced.
``preprocessing_logs``
    One row per step of a run, in order. A table rather than a JSON blob on the run,
    because the spec asks for the log as a resource and because "show me every
    one-hot step across every run" should be a query, not a scan.

Two conventions hold everywhere, both from the spec:

* Every table carries ``project_id``. Phase 1 has no accounts and everything lands in
  the default project, but a column that exists from the start is a filter later rather
  than a migration of live data.
* Every table carries ``created_at``, set server-side in UTC.

JSON columns
------------
Profiles and log details are stored as JSON text. They are documents — deeply nested,
read whole, never joined on — and normalising them into columns would mean a migration
every time an explanation gains a field. What *is* promoted to real columns is anything
worth querying or sorting by.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    func,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from app.config import DATABASE_URL, DEFAULT_PROJECT_ID

__all__ = [
    "Base",
    "Dataset",
    "Profile",
    "PreprocessingRun",
    "PreprocessingLog",
    "Workspace",
    "Compilation",
    "HistoryEntry",
    "ExperimentRecord",
    "CachedResult",
    "engine",
    "SessionLocal",
    "session_scope",
    "get_session",
    "init_db",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base. ``dict`` maps to SQLite JSON via SQLAlchemy's JSON type."""

    type_annotation_map = {dict[str, Any]: JSON, list[dict[str, Any]]: JSON}


class TimestampedProjectMixin:
    """The two columns the spec requires on every table."""

    project_id: Mapped[str] = mapped_column(
        String(64), default=DEFAULT_PROJECT_ID, index=True, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=func.now(), nullable=False
    )


class Dataset(TimestampedProjectMixin, Base):
    """One uploaded file."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    #: Storage key for the original bytes, not a filesystem path.
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    n_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    n_columns: Mapped[int] = mapped_column(Integer, nullable=False)
    encoding: Mapped[str] = mapped_column(String(64), nullable=False)
    delimiter: Mapped[str] = mapped_column(String(32), nullable=False)
    #: Health score 0-100. A column rather than part of the profile JSON because it is
    #: the one number anyone wants to sort a list of datasets by.
    health_score: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    #: Sentences describing each format repair applied on the way in.
    cleaning: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)

    #: Digest of the parsed table's contents — see ``services/fingerprint.py``. This is
    #: what makes "someone already ran this exact data" a lookup rather than a guess,
    #: and it is deliberately not the hash of the uploaded bytes: the same sheet
    #: re-saved is the same dataset, and a cache keyed on bytes would miss it.
    #:
    #: Nullable because rows uploaded before Stage 8 existed have none, and a dataset
    #: without one simply never hits the cache.
    content_hash: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    #: The fingerprint scheme ``content_hash`` was computed under. Compared before two
    #: hashes are ever called equal.
    fingerprint_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    profile: Mapped["Profile | None"] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", uselist=False
    )
    runs: Mapped[list["PreprocessingRun"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan", order_by="PreprocessingRun.created_at"
    )


class Profile(TimestampedProjectMixin, Base):
    """What we measured about one dataset."""

    __tablename__ = "profiles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    dataset_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False
    )
    n_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    n_columns: Mapped[int] = mapped_column(Integer, nullable=False)
    duplicate_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    missing_cells: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    health_score: Mapped[int] = mapped_column(Integer, nullable=False, default=100)
    #: Per-column records, the correlated pairs, the leakage flags and the class
    #: balance — the whole document the profile dashboard renders.
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    dataset: Mapped[Dataset] = relationship(back_populates="profile")


class PreprocessingRun(TimestampedProjectMixin, Base):
    """One execution of the pipeline over one dataset."""

    __tablename__ = "preprocessing_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False
    )
    target: Mapped[str] = mapped_column(String(255), nullable=False)
    task: Mapped[str] = mapped_column(String(32), nullable=False)
    scaler: Mapped[str] = mapped_column(String(32), nullable=False)
    high_card_encoder: Mapped[str] = mapped_column(String(32), nullable=False)
    test_size: Mapped[float] = mapped_column(Float, nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False)
    train_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    test_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    n_features: Mapped[int] = mapped_column(Integer, nullable=False)
    #: Storage key of the joblib-serialised fitted ColumnTransformer.
    pipeline_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    took_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    #: The full response document, so a run can be re-served exactly as first computed
    #: without refitting anything.
    payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    dataset: Mapped[Dataset] = relationship(back_populates="runs")
    logs: Mapped[list["PreprocessingLog"]] = relationship(
        back_populates="run", cascade="all, delete-orphan", order_by="PreprocessingLog.step"
    )


class PreprocessingLog(TimestampedProjectMixin, Base):
    """One step of one run — the glass-box record, one row at a time."""

    __tablename__ = "preprocessing_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("preprocessing_runs.id", ondelete="CASCADE"),
        index=True, nullable=False,
    )
    step: Mapped[int] = mapped_column(Integer, nullable=False)
    stage: Mapped[str] = mapped_column(String(32), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    #: Comma-separated column list. The spec names this field ``column``; the machine
    #: readable list is in ``params`` alongside everything else structured.
    column: Mapped[str] = mapped_column(Text, nullable=False, default="")
    transformer: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    params: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    #: Plain English, written for someone with no ML background.
    reason: Mapped[str] = mapped_column(Text, nullable=False, default="")
    before: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    after: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    run: Mapped[PreprocessingRun] = relationship(back_populates="logs")


# --------------------------------------------------------------------------------------
# Engine and sessions
# --------------------------------------------------------------------------------------

#: ``check_same_thread=False`` because Starlette runs sync routes in a worker thread,
#: which is not the thread that created the connection. Safe here: SQLAlchemy's pool
#: hands one connection to one caller at a time.
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    future=True,
)

if DATABASE_URL.startswith("sqlite"):

    @event.listens_for(engine, "connect")
    def _enforce_foreign_keys(dbapi_connection, _record) -> None:  # pragma: no cover
        """Turn on SQLite's foreign-key enforcement, per connection.

        SQLite accepts ``ON DELETE CASCADE`` in a schema and then ignores it unless this
        pragma is set, and it is off by default — so every cascade declared above was
        documentation rather than behaviour. Deleting a dataset would have left its
        profile, runs, plans and workspace behind, pointing at a row that no longer
        exists. The pragma is per-connection, not per-database, which is why it is set
        on the pool's connect event rather than once at startup.
        """
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        # Write-ahead logging and a patient writer, both of which only started to
        # matter when runs moved to worker processes. Before that one process wrote to
        # this file; now a worker writes the run row and its progress while the web
        # process serves reads of both. SQLite's default rollback journal makes a reader
        # and a writer exclude each other, and its default busy timeout is zero — so the
        # second writer does not wait, it fails immediately with "database is locked".
        # WAL lets readers carry on through a write, and five seconds is far longer than
        # any statement here holds the lock.
        #
        # Neither is a substitute for PostgreSQL under real concurrency, which is what
        # the deployment notes say to use. They make the SQLite default honest for one
        # person with a worker, rather than a file that corrupts a run under timing.
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


@contextmanager
def session_scope() -> Iterator[Session]:
    """A session that commits on success and rolls back on any exception."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_session() -> Iterator[Session]:
    """FastAPI dependency. One session per request, closed when the response is done."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def init_db() -> None:
    """Create any missing tables.

    Alembic owns the schema; this exists for tests and for a first run against an empty
    file, where waiting on a migration to create four tables helps nobody. The two agree
    because both are generated from the models above.
    """
    Base.metadata.create_all(engine)


# --------------------------------------------------------------------------------------
# The interactive workspace
# --------------------------------------------------------------------------------------
#
# The tables above record what the glass-box engine did to a dataset. These three record
# what the *user* is doing with it: the pipeline they have configured, the code they have
# edited, every compile they have run, and the trail of changes that lets them go back.


class Workspace(TimestampedProjectMixin, Base):
    """One user's working state over one dataset.

    Exactly one per dataset. A workspace holds the configuration and, separately, the
    code — because the moment a user edits the code by hand the two can diverge, and
    which one is authoritative becomes a fact the interface has to state rather than
    guess. ``code_is_edited`` is that fact.
    """

    __tablename__ = "workspaces"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("datasets.id", ondelete="CASCADE"),
        index=True, unique=True, nullable=False,
    )
    #: The PipelineConfig, as written by the toggles.
    config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    #: The code as it currently stands in the editor.
    code: Mapped[str] = mapped_column(Text, nullable=False, default="")
    #: True once the user's code differs from what the config would generate. From then
    #: on the code is what runs, and the workspace says so rather than letting the
    #: toggles imply otherwise.
    code_is_edited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    #: The id of the last compile that succeeded, so "unsaved changes" is answerable.
    last_compilation_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    #: Health of the dataset as uploaded, measured once.
    baseline_health: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    dataset: Mapped[Dataset] = relationship()
    compilations: Mapped[list["Compilation"]] = relationship(
        back_populates="workspace", cascade="all, delete-orphan",
        order_by="Compilation.created_at.desc()",
    )
    history: Mapped[list["HistoryEntry"]] = relationship(
        back_populates="workspace", cascade="all, delete-orphan",
        order_by="HistoryEntry.created_at.desc()",
    )


class Compilation(TimestampedProjectMixin, Base):
    """One execution of a pipeline — what ran, what it produced, what it cost.

    Failures are rows here too. A compile that raised is something the user needs to
    read, come back to, and compare against the one before it; discarding it because it
    did not succeed would throw away the more interesting half of the history.
    """

    __tablename__ = "compilations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False)  # success | error
    #: Exactly what was executed, so a run can always be reproduced.
    code: Mapped[str] = mapped_column(Text, nullable=False)
    #: The config at the time, or null when the code had been hand-edited.
    config: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="pipeline")
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    logs: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    error: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    #: Shape before and after, and the per-step report the script emitted.
    result: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    health_before: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    health_after: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    #: Storage key of the processed CSV, when one was produced.
    output_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    sandbox: Mapped[str] = mapped_column(String(32), nullable=False, default="none")

    workspace: Mapped[Workspace] = relationship(back_populates="compilations")


class HistoryEntry(TimestampedProjectMixin, Base):
    """One change the user made, and the state it produced.

    Stores the whole configuration rather than a diff. A diff is smaller and would make
    "restore this point" a replay of every entry since — which is fragile, and wrong the
    first time an entry fails to apply. A config is a few hundred bytes.
    """

    __tablename__ = "history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    workspace_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("workspaces.id", ondelete="CASCADE"), index=True, nullable=False
    )
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    config: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    code: Mapped[str | None] = mapped_column(Text, nullable=True)

    workspace: Mapped[Workspace] = relationship(back_populates="history")


# --------------------------------------------------------------------------------------
# The plan and the run
# --------------------------------------------------------------------------------------
#
# The tables above record a *configuration* applied to a dataset and the compilations it
# produced. These two record the spec's §4 and §6 objects, which are different things:
#
# ``plans``
#     A per-column decision document — what happens to each column and why — that the
#     user reviews and edits before anything executes. Versioned, and **immutable once
#     written**: an edit writes a new row with the next version rather than changing the
#     one a run may already point at. That is what makes "this run used that plan" a
#     fact rather than a hope, and it is why the table's primary key is a plan id while
#     its identity is ``(dataset_id, version)``.
#
# ``runs``
#     One execution of one plan version, with the artifacts it produced. A run records
#     the plan id *and* the version it used, and additionally stores the whole plan
#     document as its own ``plan.json`` artifact — belt and braces, so a run can be
#     explained from its artifacts alone even if the database is unavailable.
#
# A run is never updated after it finishes. ``status`` moves ``running`` → ``succeeded``
# or ``failed`` exactly once, and a failed run keeps its error rather than disappearing:
# the user needs to read it, and a run that vanished on failure would make the history
# of a dataset a record of only its successes.


class Plan(TimestampedProjectMixin, Base):
    """One version of the preprocessing plan for one dataset."""

    __tablename__ = "plans"
    __table_args__ = (
        UniqueConstraint("dataset_id", "version", name="uq_plans_dataset_version"),
    )

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False
    )
    #: 1 for the proposal, incremented by every edit. Unique per dataset.
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    #: The plan this one was derived from, so an edit trail can be followed back to the
    #: original proposal.
    parent_id: Mapped[str | None] = mapped_column(
        String(32), ForeignKey("plans.id", ondelete="SET NULL"), nullable=True
    )

    target: Mapped[str] = mapped_column(String(255), nullable=False)
    task: Mapped[str] = mapped_column(String(32), nullable=False)
    #: ``proposed`` until a user edits it, then ``edited``. Promoted out of the document
    #: because "show me the plans a user changed" should be a query.
    origin: Mapped[str] = mapped_column(String(16), nullable=False, default="proposed")
    n_columns: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    n_overridden: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    #: The whole :class:`~app.plan.PreprocessingPlan`, exactly as it will be executed.
    document: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )

    dataset: Mapped[Dataset] = relationship()
    runs: Mapped[list["Run"]] = relationship(
        back_populates="plan", cascade="all, delete-orphan", passive_deletes=True
    )


class Run(TimestampedProjectMixin, Base):
    """One execution of one plan version, and the artifacts it produced."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False
    )
    plan_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("plans.id", ondelete="CASCADE"), index=True, nullable=False
    )
    #: Copied rather than joined. A run names the exact version it used, and that answer
    #: must survive the plan table being queried differently later.
    plan_version: Mapped[int] = mapped_column(Integer, nullable=False)

    #: ``running`` | ``succeeded`` | ``failed``. A failed run is never presented as a
    #: result: every consumer checks this before reading the artifacts.
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="running")
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    target: Mapped[str] = mapped_column(String(255), nullable=False)
    task: Mapped[str] = mapped_column(String(32), nullable=False)
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    test_size: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    stratified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    train_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    test_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    n_features: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    #: A digest of the prepared data. Two runs of the same plan on the same dataset
    #: match on it or the determinism guarantee is false, which is a checkable claim
    #: rather than an argued one.
    output_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)

    #: The inference contract (`schema.json`), promoted here as well as stored as an
    #: artifact because Stage 4 will read it across many runs.
    feature_schema: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    warnings: Mapped[list[dict[str, Any]]] = mapped_column(JSON, default=list)
    checks: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    #: ``{artifact name: storage key}``. Written only after every artifact is stored, so
    #: a row never names a file that is not there.
    artifacts: Mapped[dict[str, str]] = mapped_column(JSON, default=dict)
    error: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    dataset: Mapped[Dataset] = relationship()
    plan: Mapped[Plan] = relationship(back_populates="runs")


class ExperimentRecord(TimestampedProjectMixin, Base):
    """One past experiment: what a dataset looked like, and which family won on it.

    This is Stage 4's experiment history — the corpus a new dataset is compared against.
    A record is not a run of this product's UI: most of them come from the offline
    corpus builder, which fetches a public dataset, prepares it through Stages 1-3 and
    cross-validates the candidate families to find out which actually won. The label is
    measured, not asserted.

    Three choices here are load-bearing.

    **The meta-features are stored twice.** The eight named in PRD.md §10 are real
    columns, because a meta-learner filters and sorts on them and because the
    convention stated at the top of this module is that anything worth querying is
    promoted. The full vector, including the derived features, is also kept whole in
    ``meta_features`` so that adding a fifteenth feature is a backfill rather than a
    migration.

    **Every family's score is kept, not just the winner's.** A corpus of winners cannot
    tell "Random Forest won by a mile" from "Random Forest won by 0.001", and the second
    should never produce a confident recommendation.

    **``holdout`` exists so the KPI can be honest.** NFR-018 measures the engine on
    datasets that never seeded it. The similarity search filters these out, and a test
    asserts that a holdout record can never be returned as a neighbour. Without the
    flag the KPI would be measured on the records that produced the answer, which is
    not a measurement of anything.
    """

    __tablename__ = "experiment_records"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)

    #: ``openml`` for a seeded record, ``local`` for one grown from a real run here.
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="openml")
    #: The OpenML data id, or the run id for a local record. Together with ``source``
    #: this is what makes the builder resumable without re-fetching.
    source_ref: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)

    target: Mapped[str] = mapped_column(String(255), nullable=False)
    task: Mapped[str] = mapped_column(String(32), index=True, nullable=False)

    #: Vectors stamped with a different version are never compared — see
    #: ``services/metafeatures.py``. Indexed because every search filters on it.
    metafeature_version: Mapped[int] = mapped_column(Integer, index=True, nullable=False)

    #: The eight from PRD.md §10, promoted so a search is a query rather than a scan.
    n_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    n_cols: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    n_numerical: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    n_categorical: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    sparsity: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    imbalance_ratio: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    mean_abs_correlation: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    n_classes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    #: The whole vector, derived features included.
    meta_features: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    #: The label, and the evidence for it.
    best_family: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    family_scores: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    metric: Mapped[str] = mapped_column(String(32), nullable=False, default="accuracy")
    folds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    seed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    training_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    #: Reserved for evaluation. Never returned by the similarity search.
    holdout: Mapped[bool] = mapped_column(Boolean, index=True, nullable=False, default=False)

    __table_args__ = (
        #: One record per dataset per source. Re-seeding is an update, not a duplicate
        #: that would let one dataset vote several times in a KNN.
        UniqueConstraint("source", "source_ref", name="uq_experiment_source_ref"),
    )


# --------------------------------------------------------------------------------------
# Reuse — a finished experiment, kept so the next person does not repeat it
# --------------------------------------------------------------------------------------
#
# Training six families is the expensive part of this product, and it is also the most
# repeatable: the same table, the same target and the same task produce the same
# leaderboard, because every stage between them is seeded. When that triple has been
# seen before there is nothing to learn from doing it again, only time to spend.
#
# This table is that memory. It is separate from `experiment_records` on purpose, and
# the difference is worth stating because the two look alike:
#
#   `experiment_records` is a *corpus*. It answers "which family tends to win on
#   datasets shaped like this one", across many different datasets, by similarity. It
#   is deliberately lossy — meta-features, not data.
#
#   `cached_results` is an *index*. It answers "has exactly this experiment already been
#   run", by identity, and returns the actual leaderboard and explanation that were
#   produced. Nothing about it is approximate.
#
# Answering the first question with the second would be a recommendation built from one
# neighbour; answering the second with the first would be serving someone else's numbers
# for their data.


class CachedResult(TimestampedProjectMixin, Base):
    """One finished experiment, keyed by the data and the question asked of it.

    The two stored payloads are the exact ``models`` and ``explain`` artifacts the
    original run wrote, so a cache hit serves the same bytes the original user saw
    rather than a reconstruction of them. They are JSON columns rather than storage
    keys because a hit must not depend on the original run's artifacts still existing:
    datasets get deleted, and the point of this table is to outlive the run that
    filled it.

    ``source_run_id`` is kept for provenance — a hit says whose experiment it is
    serving and when — but deliberately carries no foreign key. The run it names may be
    deleted along with its dataset, and that must not take the cached result with it.
    """

    __tablename__ = "cached_results"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)

    #: The identity half of the key: see ``services/fingerprint.py``.
    content_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    fingerprint_version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    #: The question half of the key. The same table asked a different question is a
    #: different experiment and gets its own row.
    target: Mapped[str] = mapped_column(String(255), nullable=False)
    task: Mapped[str] = mapped_column(String(32), nullable=False)

    #: Promoted out of ``models`` so a list of what is cached is a query rather than a
    #: scan through six JSON documents.
    best_family: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    primary_metric: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    primary_metric_value: Mapped[float | None] = mapped_column(Float, nullable=True)

    #: The leaderboard and the winner's explanation, exactly as they were served.
    models: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    explain: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    #: What it cost the first time, so a hit can say what it saved.
    training_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    #: Provenance, shown to whoever gets the hit. No foreign key — see the class
    #: docstring.
    source_run_id: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    source_dataset_id: Mapped[str] = mapped_column(String(32), nullable=False, default="")
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False, default="")

    n_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    n_columns: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    #: How many times this row has been served. A counter rather than a log: the
    #: interesting number is "did reuse happen", and a row per hit would be a table
    #: that grows with traffic for an answer nobody asks per-event.
    hits: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_hit_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        #: One row per experiment. Training the same thing twice — which happens when a
        #: user forces a retrain — updates this row rather than adding a second answer
        #: to the same question.
        UniqueConstraint(
            "content_hash",
            "fingerprint_version",
            "target",
            "task",
            name="uq_cached_result_identity",
        ),
    )


# --------------------------------------------------------------------------------------
# Training jobs
# --------------------------------------------------------------------------------------
#
# Training six families used to be something that happened inside one HTTP request: the
# browser asked, waited, and got a leaderboard. That works while the work is seconds
# long and in this process. Handing the fits to workers breaks both assumptions — the
# request returns before the work does, and the work happens somewhere that cannot write
# to the caller's memory — so the job needs a row of its own, and its progress needs
# somewhere every process can see.


class TrainingJob(TimestampedProjectMixin, Base):
    """One attempt to train the six families against one run."""

    __tablename__ = "training_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("runs.id", ondelete="CASCADE"), index=True, nullable=False
    )

    #: ``queued`` | ``running`` | ``succeeded`` | ``failed``. A job that fails keeps its
    #: row and its reason, like a run does: "it did not work" is information.
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="queued", index=True)

    #: ``threads`` or ``celery`` — which executor actually ran it, recorded rather than
    #: inferred from configuration, because configuration changes and this row is
    #: evidence about a job that already happened.
    backend: Mapped[str] = mapped_column(String(16), nullable=False, default="celery")

    #: Celery's id for the chord, where there was one. Null on the thread path.
    dispatch_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    error: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)


class ProgressEvent(TimestampedProjectMixin, Base):
    """One thing that happened during a preprocessing run, visible to every process.

    This used to be a ring buffer in memory, and that was right while a run happened
    inside the request that asked for it: one process produced the events and the same
    process served them. Runs are queued to workers now, so the buffer was written in
    one process and read in another — which is to say never read. The narration went
    silent while every other part of the run kept working, which is the worst shape a
    bug can have.

    Keyed by *stream id* rather than by run id, because a stream id is not always a run:
    a browser subscribes to a token of its own before the run exists, so that it cannot
    miss the first events, and that token has no row anywhere. One emit writes one row
    per stream it is addressed to, exactly as the buffer kept one copy per stream.

    Bounded two ways, because this is a log nobody prunes by hand: each stream keeps its
    last ``PROGRESS_BUFFER`` events, and events older than ``PROGRESS_TTL_SECONDS`` are
    dropped wholesale. A progress event has no value once the run it describes is over
    and read — the §5 log artifact is the durable record, and it is written by the run
    itself.
    """

    __tablename__ = "progress_events"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)

    #: The stream this copy belongs to: a run id, or a client's own token. No foreign
    #: key, deliberately — a token names no row, and a run deleted while a browser is
    #: still reading its tail should not take the tail with it.
    stream_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)

    #: Monotonic within a stream. What a client resumes from after a dropped
    #: connection, via ``Last-Event-ID``.
    seq: Mapped[int] = mapped_column(Integer, nullable=False)

    #: Whether this is the event that ends the stream. Stored rather than derived so
    #: that "has this finished?" is an indexed lookup and not a scan of every event.
    terminal: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    #: The §C1 event, exactly as the stream serves it.
    event: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    __table_args__ = (
        UniqueConstraint("stream_id", "seq", name="uq_progress_event_seq"),
    )


class TrainingEvent(TimestampedProjectMixin, Base):
    """One thing that happened during a training job, visible to every process.

    The same reasoning as :class:`ProgressEvent`, arrived at first. The six fits happen
    in worker processes that share no memory with the server holding the browser's
    connection, so an in-memory buffer would be written in one process and read in
    another.

    A table is the one place every process can already reach, whatever the broker is —
    and unlike a Redis channel it is still there after a restart, so a job that finished
    while nobody was watching can still be replayed.

    Kept separate from :class:`ProgressEvent` rather than merged into it: this one is
    keyed by a job that exists, cascades with it, and is part of the job's permanent
    record, where progress events are a capped, throwaway narration keyed by anything a
    client cares to name.
    """

    __tablename__ = "training_events"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    job_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("training_jobs.id", ondelete="CASCADE"), index=True, nullable=False
    )

    #: Monotonic within a job, assigned by the writer under the job's row lock, so a
    #: reader can resume from a sequence number rather than a timestamp.
    seq: Mapped[int] = mapped_column(Integer, nullable=False)

    #: The §C1 event, exactly as the stream serves it.
    event: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    __table_args__ = (
        UniqueConstraint("job_id", "seq", name="uq_training_event_seq"),
    )


class AdvisorCall(TimestampedProjectMixin, Base):
    """One consultation of the advisory LLM, kept so it can be audited after the fact.

    Both halves of the exchange are stored. `request_payload` is the whole of what left
    this machine, which is what makes the privacy rule checkable by someone who was not
    watching at the time: they can read the row and see for themselves that it holds no
    data of theirs. `response_payload` and `decisions` together say what was proposed
    and what was actually done with each proposal, so "the model chose my target" can
    be confirmed or refuted rather than argued about.

    `error` is Text and is written by `gemini._safe_error`, which strips the API key. No
    column of this table may ever hold a credential.
    """

    __tablename__ = "advisor_calls"

    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("datasets.id", ondelete="CASCADE"), index=True, nullable=False
    )
    #: SHA-256 of the canonical payload. The cache key, with `model`: the same questions
    #: about the same file get the same answer rather than a fresh opinion.
    payload_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model: Mapped[str] = mapped_column(String(128), nullable=False)

    request_payload: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    response_payload: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    #: The `AdvisorDecision` list: what was proposed, what was adopted, and why not.
    decisions: Mapped[list[Any]] = mapped_column(JSON, nullable=False, default=list)

    prompt_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    response_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    #: ok | rejected | error | cached
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ok")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
