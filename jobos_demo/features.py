"""Incremental title and body embedding cache from the recommender."""

from __future__ import annotations

import hashlib
import os
import re
import time
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
#: The model reads ~128 word pieces: the title plus the opening of the
#: description is what fits, and it is where a posting says what the job is.
_DESCRIPTION_CHARS = 700


def model_cache_dir() -> str:
    """Cache the optional local model between runs."""
    return os.environ.get("FASTEMBED_CACHE_PATH") or str(
        Path.home() / ".cache" / "jobos-demo" / "models"
    )


@lru_cache(maxsize=2)
def _model(name: str):
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=name, cache_dir=model_cache_dir())


def embed_texts(
    texts: Sequence[str], model_name: str = MODEL, batch: int = 128
) -> np.ndarray:
    """L2-normalised float32 vectors, one row per text, in order."""
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    vectors = np.asarray(
        list(_model(model_name).embed(list(texts), batch_size=batch)), dtype=np.float32
    )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-9)


def job_title_text(row: dict[str, Any]) -> str:
    title = str(row["title"])
    english = row.get("english_title")
    return f"{title} ({english})" if english else title


def job_body_text(row: dict[str, Any]) -> str:
    description = re.sub(r"\s+", " ", str(row.get("description") or "")).strip()
    return f"{job_title_text(row)}. {description[:_DESCRIPTION_CHARS]}"


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")


def cached_vectors(
    kind: str,
    rows: Sequence[dict[str, Any]],
    store_dir: Path,
    *,
    model_name: str = MODEL,
    embedder: Callable[[Sequence[str]], np.ndarray] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """(vectors aligned with `rows`, timing) for kind in {"title", "body"}."""
    text_of = {"title": job_title_text, "body": job_body_text}[kind]
    embed = embedder or (lambda texts: embed_texts(texts, model_name))
    ids = [str(row["job_id"]) for row in rows]
    texts = [text_of(row) for row in rows]
    hashes = [_digest(text) for text in texts]
    path = store_dir / f"emb_{kind}_{_slug(model_name)}.npz"
    cached: dict[str, np.ndarray] = {}
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            for job_id, digest, vector in zip(
                data["ids"], data["hashes"], data["vectors"]
            ):
                cached[f"{job_id}\x1f{digest}"] = vector
    missing = [
        n for n, key in enumerate(zip(ids, hashes)) if "\x1f".join(key) not in cached
    ]
    started = time.perf_counter()
    fresh = embed([texts[n] for n in missing]) if missing else None
    elapsed = time.perf_counter() - started
    dim = (
        fresh.shape[1]
        if fresh is not None and len(fresh)
        else (next(iter(cached.values())).shape[0] if cached else 384)
    )
    vectors = np.zeros((len(ids), dim), dtype=np.float32)
    fresh_at = {n: k for k, n in enumerate(missing)}
    for n, key in enumerate(zip(ids, hashes)):
        vectors[n] = fresh[fresh_at[n]] if n in fresh_at else cached["\x1f".join(key)]
    if missing or len(cached) != len(ids):
        store_dir.mkdir(parents=True, exist_ok=True)
        # Keep only currently supplied rows, including on deletion-only refreshes.
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array(ids), hashes=np.array(hashes), vectors=vectors)
        tmp.replace(path)
    return vectors, {
        "embedded": len(missing),
        "reused": len(ids) - len(missing),
        "seconds": round(elapsed, 1),
    }
