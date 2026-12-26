"""A content fingerprint for an uploaded table, so the same data is recognised twice.

Why this exists
---------------
Stage 8 reuses a finished experiment rather than repeating it. That is only safe if
"the same dataset" means the same *data*, not the same filename: two people exporting
the same sheet get ``students.csv`` and ``students (1).csv``, and a cache keyed on the
name would miss every time while a cache keyed on the upload's bytes would miss
whenever one of them re-saved the file and changed a line ending.

So the key is computed from the parsed frame, after ingestion has already repaired
delimiters, encodings and placeholder blanks. Two files that parse to the same table
share a fingerprint however they were written.

Why row order is part of it
---------------------------
It would be easy to sort the rows first and call a shuffled file the same dataset. That
would be wrong *here*, specifically because of what the fingerprint is used for. The
train/test split is taken with a fixed seed over the rows in file order, so a shuffled
file produces a different holdout, different scores and a different winner. Serving the
stored leaderboard for it would be presenting numbers the user could not reproduce from
their own file — which is the one thing this product does not do. A reordered file is a
different experiment, and it gets a different fingerprint.

Why there is a version
----------------------
``pandas.util.hash_pandas_object`` is fast because it is vectorised, and it is stable
within a pandas version but not promised across them. Rather than pretend otherwise,
every fingerprint is stamped with :data:`FINGERPRINT_VERSION` and two fingerprints are
only ever compared when their versions match — the same discipline
``services/metafeatures.py`` already applies to its vectors. A pandas upgrade that
changes the hashing is then a bumped constant and a cold cache, not silently wrong
matches.
"""

from __future__ import annotations

import hashlib

import pandas as pd

__all__ = ["FINGERPRINT_VERSION", "content_hash", "column_signature"]

#: Bump this when anything below changes what a given frame hashes to. Records stamped
#: with a different version are never compared, so a bump costs a cold cache and never
#: a wrong match.
FINGERPRINT_VERSION = 1


def _canonical_dtype(series: pd.Series) -> str:
    """A dtype name that does not change the fingerprint for an irrelevant reason.

    ``int64`` and ``Int64`` are the same column as far as a model is concerned, and so
    are ``object`` and ``string``. Narrowing them to a handful of families means a file
    read on a 32-bit build, or through a pandas release that changed a default, still
    matches the one read here.
    """
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "int"
    if pd.api.types.is_float_dtype(series):
        return "float"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    return "text"


def column_signature(frame: pd.DataFrame) -> list[str]:
    """``name:dtype`` for every column, in frame order. Useful in a diagnostic."""
    return [f"{str(name).strip()}:{_canonical_dtype(frame[name])}" for name in frame.columns]


def content_hash(frame: pd.DataFrame) -> str:
    """A hex digest of this table's contents.

    The digest covers, in order: the fingerprint version, the row count, and then for
    every column its stripped name, its canonical dtype and a digest of its values in
    row order. Column *order* therefore matters and so does row order, both deliberately
    — see the module docstring.

    Values are hashed with ``pandas.util.hash_pandas_object``, which treats a missing
    value consistently and costs one vectorised pass per column rather than a Python
    loop over every cell. On a 36,000-row file this is milliseconds; building the same
    digest cell by cell was seconds, which would have put it on the upload path as a
    thing the user waits for.
    """
    digest = hashlib.sha256()
    digest.update(f"v{FINGERPRINT_VERSION}|rows={len(frame)}".encode("utf-8"))

    for name in frame.columns:
        series = frame[name]
        digest.update(f"|{str(name).strip()}:{_canonical_dtype(series)}:".encode("utf-8"))
        # `index=False` so a frame that kept its original index and one that was reset
        # hash the same. The values are what is being identified, not their labels.
        values = pd.util.hash_pandas_object(series, index=False)
        digest.update(values.to_numpy().tobytes())

    return digest.hexdigest()
