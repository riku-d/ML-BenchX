"""Training jobs and their events

Training six families stops being something that happens inside one HTTP request. When
the fits are handed to Celery workers, two assumptions break at once: the request
returns before the work does, so the job needs a row that outlives it; and the work runs
in processes that share no memory with the server holding the browser's connection, so
its progress needs somewhere every process can see.

Hence two tables. ``training_jobs`` is the job as a resource — status, which executor
ran it, how long it took, and why it stopped if it did. ``training_events`` is its
narration, one row per event.

**A table for progress, rather than a Redis channel.** Preprocessing progress lives in
a ring buffer in memory, which suits it: produced and consumed in one process inside one
request. Training progress cannot. A table is the one place every process can already
reach whatever the broker is — a deployment on RabbitMQ, or the filesystem transport,
needs no extra component — and unlike a channel it is still there after a restart, so a
job that finished while nobody was watching can still be replayed in full.

**Purely additive.** Two new tables and their indexes. No existing table, column, index
or row is altered or removed, so an existing database upgrades with every dataset,
workspace, plan, run and experiment record intact.

The timestamp default is ``(CURRENT_TIMESTAMP)`` rather than ``now()``, for the reason
the previous migration gives: SQLite has no ``now()``, and this project runs on both.

Revision ID: b4e17c2d9f30
Revises: ca103e7ef01b
Create Date: 2026-12-19

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b4e17c2d9f30'
down_revision: Union[str, Sequence[str], None] = 'ca103e7ef01b'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        'training_jobs',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('run_id', sa.String(length=32), nullable=False),
        sa.Column('status', sa.String(length=16), nullable=False),
        sa.Column('backend', sa.String(length=16), nullable=False),
        sa.Column('dispatch_id', sa.String(length=64), nullable=True),
        sa.Column('started_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('completed_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('duration_ms', sa.Integer(), nullable=False),
        sa.Column('error', sa.JSON(), nullable=True),
        sa.Column('project_id', sa.String(length=64), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True),
                  server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
        sa.ForeignKeyConstraint(['run_id'], ['runs.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index(op.f('ix_training_jobs_run_id'), 'training_jobs', ['run_id'])
    op.create_index(op.f('ix_training_jobs_status'), 'training_jobs', ['status'])
    op.create_index(op.f('ix_training_jobs_project_id'), 'training_jobs', ['project_id'])

    op.create_table(
        'training_events',
        sa.Column('id', sa.String(length=32), nullable=False),
        sa.Column('job_id', sa.String(length=32), nullable=False),
        sa.Column('seq', sa.Integer(), nullable=False),
        sa.Column('event', sa.JSON(), nullable=False),
        sa.Column('project_id', sa.String(length=64), nullable=False),
        sa.Column('created_at', sa.DateTime(timezone=True),
                  server_default=sa.text('(CURRENT_TIMESTAMP)'), nullable=False),
        sa.ForeignKeyConstraint(['job_id'], ['training_jobs.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        # A reader resumes from a sequence number, so two writers must never be able to
        # agree on one. Six workers narrate the same job at once; this is what makes the
        # retry-on-collision in `jobs.record` correct rather than hopeful.
        sa.UniqueConstraint('job_id', 'seq', name='uq_training_event_seq'),
    )
    op.create_index(op.f('ix_training_events_job_id'), 'training_events', ['job_id'])
    op.create_index(op.f('ix_training_events_project_id'), 'training_events', ['project_id'])


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_training_events_project_id'), table_name='training_events')
    op.drop_index(op.f('ix_training_events_job_id'), table_name='training_events')
    op.drop_table('training_events')
    op.drop_index(op.f('ix_training_jobs_project_id'), table_name='training_jobs')
    op.drop_index(op.f('ix_training_jobs_status'), table_name='training_jobs')
    op.drop_index(op.f('ix_training_jobs_run_id'), table_name='training_jobs')
    op.drop_table('training_jobs')
