"""Run the curated recommendation components on fictional jobs and candidate text."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .features import MODEL, embed_texts
from .lexical import tokens
from .market import build_market, merge_observations
from .ranking import EvalCV, EvalProfile, rank_profile

# Deterministic fixture vectors, not trained embeddings. The small concept
# groups simply make the semantic-score code testable without a model download.
CONCEPTS = (
    {"data", "analytics", "analyst", "sql", "warehouse", "reporting", "bi"},
    {"python", "backend", "api", "flask", "developer", "software"},
    {"senior", "lead", "principal", "staff", "director", "manager"},
    {"design", "visual", "ux", "illustration"},
    {"finance", "accountant", "payroll", "ledger"},
    {"operations", "logistics", "inventory", "warehouse"},
    {"junior", "entry", "graduate"},
)


def fixture_embedder(texts):
    vecs = np.array(
        [
            [sum(term in group for term in tokens(text)) for group in CONCEPTS]
            for text in texts
        ],
        dtype=np.float32,
    ).reshape(len(texts), len(CONCEPTS))
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.maximum(norms, 1e-9)


def sample_profile():
    return EvalProfile(
        (
            EvalCV(
                "data",
                "Senior Analytics Engineer\nSQL Python dbt data warehouse pipelines analytics BI reporting\n5 years of experience",
            ),
            EvalCV(
                "software",
                "Senior Python Developer\nPython backend API Flask software development testing\n5 years of experience",
            ),
        ),
        "senior",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="store_true",
        help="Use local multilingual MiniLM instead of the offline fixture vectors (first run downloads model weights)",
    )
    args = parser.parse_args()
    fixture = Path(__file__).resolve().parent.parent / "examples" / "jobs.json"
    rows = merge_observations(json.loads(fixture.read_text()))
    embed = embed_texts if args.model else fixture_embedder
    model = MODEL if args.model else "fixture-concepts-v1"
    print(
        f"{len(rows)} unique fictional postings | {'Local MiniLM' if args.model else 'Offline fixture vectors'}"
    )
    with TemporaryDirectory() as cache:
        path = Path(cache)
        market = build_market(rows, path, embedder=embed, model_name=model)
        cached = build_market(rows, path, embedder=embed, model_name=model)
        print(
            f"Initial title vectors: {market.timings['title_vectors']['embedded']} embedded; cached refresh: {cached.timings['title_vectors']['reused']} reused"
        )
        ranked = rank_profile(sample_profile(), market, top=5, embed=embed)
        print(
            "\nTop recommendations for a fictional experienced data/software candidate (5+ years):"
        )
        for rank, i in enumerate(ranked.order, 1):
            job = market.rows[i]
            cv, confidence = ranked.cv[i]
            print(
                f"{rank}. {job['title']} — {job['company']} | CV: {cv or 'not assigned (' + confidence + ')'}"
            )


if __name__ == "__main__":
    main()
