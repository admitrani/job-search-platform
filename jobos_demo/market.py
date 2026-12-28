"""Prepare a standalone market with the original normalization and feature cache."""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .features import MODEL, cached_vectors
from .lexical import TfidfIndex
from .ranking import Market
from .urls import canonicalize_job_url


def merge_observations(rows: Sequence[dict]) -> list[dict]:
    """Merge observations only when the supplied job-specific URLs agree.

    The caller must supply a confirmed application target for each record.
    Full cross-source identity inference belongs to the original application;
    the demo intentionally restricts identity to this explicit key.
    """
    records: dict[str, dict] = {}
    for row in rows:
        key = canonicalize_job_url(row["apply_url"])
        if not key:
            raise ValueError("A confirmed job-specific application URL is required")
        if key in records:
            current = records[key]
            if current["job_id"] != row["job_id"]:
                raise ValueError("Conflicting IDs for the same application target")
            current["sources"].add(row["source"])
        else:
            records[key] = {**row, "sources": {row["source"]}}
    return list(records.values())


def build_market(
    rows: Sequence[dict],
    store_dir: Path,
    *,
    embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
    model_name: str = MODEL,
) -> Market:
    """Build indexes and reuse vectors by canonical job ID and content hash."""
    rows = list(rows)
    ids = [r["job_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate job IDs")
    title_vecs, t1 = cached_vectors(
        "title", rows, store_dir, model_name=model_name, embedder=embedder
    )
    body_vecs, t2 = cached_vectors(
        "body", rows, store_dir, model_name=model_name, embedder=embedder
    )
    return Market(
        ids,
        rows,
        title_vecs,
        body_vecs,
        TfidfIndex(
            [
                f"{r['title']} {r.get('english_title') or ''} {r['title']} {r.get('description') or ''}"
                for r in rows
            ]
        ),
        TfidfIndex([f"{r['title']} {r.get('english_title') or ''}" for r in rows]),
        {"title_vectors": t1, "body_vectors": t2},
    )
