"""dataset fingerprint, and the cache that lets an experiment be reused

Two changes, one purpose. ``datasets`` gains a digest of the parsed table's contents so
that the same data uploaded twice is recognised as the same data, whatever it was
called or however it was re-saved. ``cached_results`` stores the leaderboard and the
winner's explanation against that digest plus the target and task, so the second person
to ask the same question of the same table is answered from the database instead of six
more model fits.

The digest is nullable: datasets uploaded before this migration have none, and one
without a digest simply never hits the cache rather than being backfilled with a guess.

Revision ID: e2b9d47a6c18
Revises: c7f3a1b85e42
Create Date: 2026-12-23
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "e2b9d47a6c18"
down_revision = "c7f3a1b85e42"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("datasets", sa.Column("content_hash", sa.String(length=64), nullable=True))
    op.add_column(
        "datasets",
        sa.Column("fingerprint_version", sa.Integer(), nullable=False, server_default="0"),
    )
    op.create_index(
        op.f("ix_datasets_content_hash"), "datasets", ["content_hash"], unique=False
    )

    op.create_table(
        "cached_results",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("fingerprint_version", sa.Integer(), nullable=False),
        sa.Column("target", sa.String(length=255), nullable=False),
        sa.Column("task", sa.String(length=32), nullable=False),
        sa.Column("best_family", sa.String(length=64), nullable=False),
        sa.Column("primary_metric", sa.String(length=32), nullable=False),
        sa.Column("primary_metric_value", sa.Float(), nullable=True),
        sa.Column("models", sa.JSON(), nullable=False),
        sa.Column("explain", sa.JSON(), nullable=False),
        sa.Column("training_ms", sa.Integer(), nullable=False),
        # No foreign key to runs, deliberately. The cached answer must outlive the run
        # that produced it: a dataset gets deleted, its runs cascade away, and the
        # experiment is still a true thing that happened and still worth not repeating.
        sa.Column("source_run_id", sa.String(length=32), nullable=False),
        sa.Column("source_dataset_id", sa.String(length=32), nullable=False),
        sa.Column("source_filename", sa.String(length=255), nullable=False),
        sa.Column("n_rows", sa.Integer(), nullable=False),
        sa.Column("n_columns", sa.Integer(), nullable=False),
        sa.Column("hits", sa.Integer(), nullable=False),
        sa.Column("last_hit_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        # One answer per question. A forced retrain updates the row rather than leaving
        # two different leaderboards for an identical experiment.
        sa.UniqueConstraint(
            "content_hash",
            "fingerprint_version",
            "target",
            "task",
            name="uq_cached_result_identity",
        ),
    )
    op.create_index(
        op.f("ix_cached_results_content_hash"), "cached_results", ["content_hash"], unique=False
    )
    op.create_index(
        op.f("ix_cached_results_project_id"), "cached_results", ["project_id"], unique=False
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_cached_results_project_id"), table_name="cached_results")
    op.drop_index(op.f("ix_cached_results_content_hash"), table_name="cached_results")
    op.drop_table("cached_results")
    op.drop_index(op.f("ix_datasets_content_hash"), table_name="datasets")
    op.drop_column("datasets", "fingerprint_version")
    op.drop_column("datasets", "content_hash")
