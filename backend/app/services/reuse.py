"""Stage 8 — serving a finished experiment instead of repeating it.

The claim this module makes
---------------------------
If the data is identical, the question is identical, and every stage between them is
seeded, then training again produces the leaderboard that is already stored. So it is
not run. The user gets that leaderboard, the winner's explanation, and a plain statement
of whose experiment it came from and when.

That claim rests entirely on the three parts of the key being exact:

* the **data**, by content digest — see :mod:`app.services.fingerprint`, which also
  explains why a reordered file is deliberately a different dataset;
* the **target**, because the same table predicting a different column is a different
  experiment;
* the **task**, because classification and regression are scored on different metrics
  and a cached accuracy is meaningless to a regression.

Anything looser would be serving someone else's numbers for your data, which is the
failure this whole product is built to avoid. So there is no fuzzy matching here and
there never should be: similarity between datasets is a real and useful idea, and it
already has a home in :mod:`app.services.metalearning`, where it produces a *suggestion*
rather than a result.

What a hit does not do
----------------------
It does not skip preprocessing. The run has already happened by the time training is
asked for — the user has seen their own columns prepared, with their own numbers, and
the held-out rows written. What is skipped is only the six fits, which are the part
whose answer cannot differ.

It also does not hide itself. Every hit writes an event into the job's narration and
carries ``reused`` in the leaderboard payload, so a screen can say where the numbers
came from. A cache that silently answers for a model nobody trained would be the most
expensive kind of magic in a product like this one.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import CachedResult, Dataset, Run
from app.services.fingerprint import FINGERPRINT_VERSION
from app.services.planning import artifact_key
from app.storage import get_storage

__all__ = ["lookup", "serve", "remember", "describe"]


def lookup(
    session: Session,
    content_hash: str | None,
    target: str,
    task: str,
    fingerprint_version: int = FINGERPRINT_VERSION,
) -> CachedResult | None:
    """The stored experiment for this exact data and question, or ``None``.

    A dataset with no digest — one uploaded before Stage 8 — returns ``None`` rather
    than matching loosely. So does a digest computed under a different fingerprint
    version, which is the whole reason the version is stored alongside it.

    Only a row that actually carries a leaderboard is returned. A row with an empty
    ``models`` payload would be a hit that serves nothing, and the caller would have no
    better option than to train anyway — so it is treated as a miss here, once, rather
    than as a special case in each caller.
    """
    if not content_hash:
        return None

    row = session.scalars(
        select(CachedResult).where(
            CachedResult.content_hash == content_hash,
            CachedResult.fingerprint_version == fingerprint_version,
            CachedResult.target == target,
            CachedResult.task == task,
        )
    ).first()

    if row is None or not (row.models or {}).get("models"):
        return None
    return row


def describe(cached: CachedResult) -> dict[str, Any]:
    """What a hit says about itself, for an event payload or an API response."""
    return {
        "reused": True,
        "cached_result_id": cached.id,
        "source_run_id": cached.source_run_id,
        "source_filename": cached.source_filename,
        "source_dataset_id": cached.source_dataset_id,
        "first_trained_at": cached.created_at.isoformat() if cached.created_at else None,
        "best_family": cached.best_family,
        "primary_metric": cached.primary_metric,
        "primary_metric_value": cached.primary_metric_value,
        "original_training_ms": cached.training_ms,
        "hits_before_this_one": cached.hits,
        "content_hash": cached.content_hash,
        "fingerprint_version": cached.fingerprint_version,
    }


def serve(session: Session, run: Run, cached: CachedResult) -> dict[str, Any]:
    """Point ``run`` at the cached leaderboard and explanation, and return the payload.

    The stored payloads are written out as this run's own ``models`` and ``explain``
    artifacts, so every existing reader — the models route, the explanation route, the
    bundle download — works unchanged and needs to know nothing about the cache. The
    alternative, teaching each of those to fall back to a different table, would be
    three places that can disagree about what this run's results are.

    The leaderboard payload gains a ``reuse`` block naming where it came from. It is
    added to the copy that is written, not to the stored row, so the cached row stays
    exactly what the original run produced however many times it is served.
    """
    models = dict(cached.models or {})
    explain = dict(cached.explain or {})
    models["reuse"] = describe(cached)

    storage = get_storage()
    written: dict[str, str] = {}
    for name, body in (("models", models), ("explain", explain)):
        key = artifact_key(run.id, name)
        storage.put(key, json.dumps(body, indent=2, default=str).encode("utf-8"))
        written[name] = key

    # Reassigned rather than mutated — SQLAlchemy tracks a JSON column by identity and
    # an in-place assignment into it is never written back. Same reason as
    # `results.persist_results`, which this deliberately mirrors.
    run.artifacts = {**(run.artifacts or {}), **written}
    session.add(run)

    cached.hits += 1
    cached.last_hit_at = datetime.now(timezone.utc)
    session.add(cached)
    session.flush()

    return models


def remember(
    session: Session,
    run: Run,
    models: dict[str, Any],
    explain: dict[str, Any],
    training_ms: int,
) -> CachedResult | None:
    """Store a finished experiment so the next identical one does not have to happen.

    Returns ``None``, having stored nothing, when there is nothing worth storing:

    * the dataset has no content digest, so nothing could ever match it;
    * no family produced a score, so the "result" is a record of a failure and serving
      it to the next person would turn one bad run into a permanent answer.

    A second training of the same experiment — which is what a forced retrain is —
    overwrites the row rather than adding a second answer to the same question. The new
    one is as true as the old one and is the one that was just measured; keeping both
    would mean a lookup had to choose, and there is no principled way to choose.
    """
    dataset = session.get(Dataset, run.dataset_id)
    if dataset is None or not dataset.content_hash:
        return None

    board = models.get("models") or []
    best = models.get("best_family") or ""
    if not board or not best:
        return None

    metric = models.get("primary_metric") or ""
    value = next(
        (
            row.get("primary_metric_value")
            for row in board
            if row.get("family") == best
        ),
        None,
    )

    row = session.scalars(
        select(CachedResult).where(
            CachedResult.content_hash == dataset.content_hash,
            CachedResult.fingerprint_version == dataset.fingerprint_version,
            CachedResult.target == run.target,
            CachedResult.task == run.task,
        )
    ).first()

    if row is None:
        row = CachedResult(
            id=uuid.uuid4().hex,
            content_hash=dataset.content_hash,
            fingerprint_version=dataset.fingerprint_version,
            target=run.target,
            task=run.task,
        )

    row.best_family = best
    row.primary_metric = metric
    row.primary_metric_value = float(value) if isinstance(value, (int, float)) else None
    # Stored without any `reuse` block: the row is what the *original* run produced, and
    # `serve` adds the provenance to each copy it hands out. Keeping one here would mean
    # a result re-trained after a cache hit remembered that it had once been a hit.
    row.models = {k: v for k, v in models.items() if k != "reuse"}
    row.explain = explain
    row.training_ms = int(training_ms)
    row.source_run_id = run.id
    row.source_dataset_id = dataset.id
    row.source_filename = dataset.filename
    row.n_rows = dataset.n_rows
    row.n_columns = dataset.n_columns

    session.add(row)
    session.flush()
    return row
