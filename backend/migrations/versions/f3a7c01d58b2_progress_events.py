"""Progress events, so a run narrates itself across a process boundary.

Preprocessing runs are queued to Celery workers now. The narration they emit used to
live in a ring buffer in the web process's memory, which worked for exactly as long as
a run happened inside the request that asked for it. A worker has its own memory, so
the events were written where nobody could read them — the stage strip and the column
animation went silent while every other part of the run kept working.

This is the answer ``training_events`` already gave for the same problem, with one
difference: the key is a *stream id*, not a run id. A browser subscribes to a token of
its own before the run is queued — that is how it is sure not to miss the first events —
and a token names no row to point a foreign key at. One emit writes one row per stream
it is addressed to, exactly as the buffer kept one copy per stream.

**Purely additive.** One new table and its indexes. No existing table, column, index or
row is altered or removed.

The timestamp default is ``(CURRENT_TIMESTAMP)`` rather than ``now()``, for the reason
the earlier migrations give: SQLite has no ``now()``, and this project runs on both.

Revision ID: f3a7c01d58b2
Revises: e2b9d47a6c18
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "f3a7c01d58b2"
down_revision = "e2b9d47a6c18"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "progress_events",
        sa.Column("id", sa.String(length=32), nullable=False),
        sa.Column("stream_id", sa.String(length=64), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column(
            "terminal", sa.Boolean(), nullable=False, server_default=sa.text("0")
        ),
        sa.Column("event", sa.JSON(), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("(CURRENT_TIMESTAMP)"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        # One stream numbers its own copies and a client resumes from that number, so
        # two rows sharing one are a bug that must not be allowed to look like ordinary
        # duplication.
        sa.UniqueConstraint("stream_id", "seq", name="uq_progress_event_seq"),
    )
    # Every read is "this stream, after this sequence number"; the sweep that keeps the
    # table bounded reads by age. Both are indexed.
    op.create_index("ix_progress_events_stream_id", "progress_events", ["stream_id"])
    op.create_index("ix_progress_events_created_at", "progress_events", ["created_at"])
    op.create_index("ix_progress_events_project_id", "progress_events", ["project_id"])


def downgrade() -> None:
    op.drop_index("ix_progress_events_project_id", table_name="progress_events")
    op.drop_index("ix_progress_events_created_at", table_name="progress_events")
    op.drop_index("ix_progress_events_stream_id", table_name="progress_events")
    op.drop_table("progress_events")
