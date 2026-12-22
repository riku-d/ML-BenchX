"""advisor calls, kept for audit

Every consultation of the advisory LLM is written here: what was sent, what came back,
and what was done with each proposal. The request is stored in full because that is
what makes the privacy rule checkable after the fact rather than merely asserted — a
reader can open the row and confirm for themselves that no row of their data left the
machine.

Revision ID: c7f3a1b85e42
Revises: b4e17c2d9f30
Create Date: 2026-12-19
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "c7f3a1b85e42"
down_revision = "b4e17c2d9f30"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "advisor_calls",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("dataset_id", sa.String(length=32), nullable=False),
        sa.Column("payload_hash", sa.String(length=64), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("request_payload", sa.JSON(), nullable=False),
        sa.Column("response_payload", sa.JSON(), nullable=True),
        sa.Column("decisions", sa.JSON(), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False),
        sa.Column("response_tokens", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        # Cascade, so deleting a dataset takes its advisory history with it. The row
        # holds a description of that dataset; keeping it after the data is gone would
        # outlive the user's decision to remove it.
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_advisor_calls_project_id"), "advisor_calls", ["project_id"], unique=False
    )
    op.create_index(
        op.f("ix_advisor_calls_dataset_id"), "advisor_calls", ["dataset_id"], unique=False
    )
    # The cache is looked up by this: a hit means an identical question about an
    # identical file, and costs nothing.
    op.create_index(
        op.f("ix_advisor_calls_payload_hash"), "advisor_calls", ["payload_hash"], unique=False
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_advisor_calls_payload_hash"), table_name="advisor_calls")
    op.drop_index(op.f("ix_advisor_calls_dataset_id"), table_name="advisor_calls")
    op.drop_index(op.f("ix_advisor_calls_project_id"), table_name="advisor_calls")
    op.drop_table("advisor_calls")
