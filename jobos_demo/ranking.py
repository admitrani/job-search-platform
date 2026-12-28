"""Hybrid retrieval and diversity, extracted from the evaluation harness.

The CV and market inputs are in-memory records. Embedding is injectable so
offline tests can exercise the same scoring path without model downloads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import embed_texts
from .lexical import TfidfIndex, cv_short_lines

CANDIDATES = 500
CV_CONFIDENT_Z = 2.0
CV_CLOSE_MARGIN = 0.25
CV_SUPPORT_Z = 2.0


@dataclass(frozen=True)
class EvalCV:
    id: str
    text: str


@dataclass(frozen=True)
class EvalProfile:
    cvs: tuple[EvalCV, ...]
    level: str = "unspecified"


@dataclass
class Market:
    ids: list[str]
    rows: list[dict]
    title_vecs: np.ndarray
    body_vecs: np.ndarray
    lex_body: TfidfIndex
    lex_title: TfidfIndex
    timings: dict[str, object] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.ids)


@dataclass
class Ranking:
    method: str
    order: list[int]  # market row indices, best first
    cv: dict[int, tuple[str, str]] = field(
        default_factory=dict
    )  # idx -> (cv_id, confidence)
    eligible: int | None = None  # baseline: size of the APPLY set
    seconds: float = 0.0
    kinds: dict[int, str] = field(
        default_factory=dict
    )  # engine: idx -> direct/adjacent


def _z(values: np.ndarray) -> np.ndarray:
    std = float(values.std())
    return (values - float(values.mean())) / (std if std > 1e-9 else 1.0)


def _cv_chunks(text: str, lines_per_chunk: int = 3) -> list[str]:
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    return [
        " ".join(lines[i : i + lines_per_chunk])
        for i in range(0, len(lines), lines_per_chunk)
    ]


def lexical_scores(cv: EvalCV, market: Market) -> np.ndarray:
    body = market.lex_body.scores(cv.text)
    title = market.lex_title.scores(" ".join(cv_short_lines(cv.text)))
    return 0.6 * _z(body) + 0.4 * _z(title)


def semantic_scores(cv: EvalCV, market: Market, *, embed=embed_texts) -> np.ndarray:
    title, body = semantic_channels(cv, market, embed=embed)
    return 0.5 * title + 0.5 * body


def semantic_channels(
    cv: EvalCV, market: Market, *, embed=embed_texts
) -> tuple[np.ndarray, np.ndarray]:
    """(title, body) z-scores: what the posting is CALLED vs what it involves."""
    lines = cv_short_lines(cv.text) or [cv.text[:200]]
    line_vecs = embed(lines)
    chunk_vecs = embed(_cv_chunks(cv.text) or [cv.text[:500]])
    title = (market.title_vecs @ line_vecs.T).max(axis=1)
    body_sims = market.body_vecs @ chunk_vecs.T
    top = np.sort(body_sims, axis=1)[:, -3:]
    body = 0.5 * top[:, -1] + 0.5 * top.mean(axis=1)
    return _z(title), _z(body)


def _per_cv(profile: EvalProfile, market: Market, scorer) -> np.ndarray:
    """(n_cvs, n_jobs) z-scored relevance of each job to each CV."""
    return np.vstack([_z(scorer(cv, market)) for cv in profile.cvs])


def _assign_cvs(
    profile: EvalProfile,
    per_cv: np.ndarray,
    order: list[int],
    support: np.ndarray | None = None,
) -> dict:
    out = {}
    for i in order:
        column = per_cv[:, i]
        ranked = np.argsort(-column)
        best = int(ranked[0])
        unsupported = support is not None and support[best, i] < CV_SUPPORT_Z
        if column[best] < CV_CONFIDENT_Z or unsupported:
            out[i] = ("", "no confident CV")
        elif (
            len(ranked) > 1 and column[best] - column[int(ranked[1])] < CV_CLOSE_MARGIN
        ):
            out[i] = (profile.cvs[best].id, "close")
        else:
            out[i] = (profile.cvs[best].id, "confident")
    return out


_LEVEL_PENALTY = {
    # stated level -> {job display_seniority: penalty in z}
    "junior": {
        "senior": 1.0,
        "lead": 1.0,
        "staff": 1.5,
        "principal": 1.5,
        "manager": 0.75,
        "director": 2.5,
        "vp": 2.5,
        "head": 2.0,
    },
    "mid": {
        "staff": 0.5,
        "principal": 0.75,
        "director": 2.0,
        "vp": 2.0,
        "head": 1.5,
        "internship": 1.0,
    },
    "senior": {"internship": 2.0, "junior": 1.0, "entry": 1.0, "vp": 1.0},
}


def level_penalty(level: str, row: dict) -> float:
    penalty = _LEVEL_PENALTY.get(level, {}).get(
        str(row["display_seniority"] or ""), 0.0
    )
    years = row["min_years_required"]
    if years is not None:
        if level == "junior" and years >= 3:
            penalty += 0.5 * min(years - 2, 4)
        elif level == "mid" and years >= 8:
            penalty += 1.0
    return penalty


def diversify(
    candidates: list[int],
    score: np.ndarray,
    market: Market,
    *,
    top: int,
    mmr: float = 0.35,
    company_cap: int = 2,
    page: int = 30,
) -> list[int]:
    """Greedy MMR on title vectors, with a per-company cap inside each page."""
    pool = list(candidates)
    if not pool or top <= 0:
        return []
    rel = score[pool]
    rel = (rel - rel.min()) / max(float(rel.max() - rel.min()), 1e-9)
    relevance = dict(zip(pool, rel.tolist()))
    chosen: list[int] = []
    chosen_vecs = np.zeros((0, market.title_vecs.shape[1]), dtype=np.float32)
    page_companies: dict[str, int] = {}
    while pool and len(chosen) < top:
        if len(chosen) % page == 0:
            page_companies = {}
        vecs = market.title_vecs[pool]
        redundancy = (
            (vecs @ chosen_vecs.T).max(axis=1) if len(chosen) else np.zeros(len(pool))
        )
        values = np.array([relevance[i] for i in pool]) - mmr * redundancy
        for position in np.argsort(-values):
            i = pool[int(position)]
            company = str(market.rows[i]["company"]).casefold()
            if page_companies.get(company, 0) < company_cap:
                break
        else:
            position = int(np.argmax(values))
            i = pool[position]
            company = str(market.rows[i]["company"]).casefold()
        chosen.append(i)
        page_companies[company] = page_companies.get(company, 0) + 1
        chosen_vecs = np.vstack([chosen_vecs, market.title_vecs[i : i + 1]])
        pool.remove(i)
    return chosen


def hybrid(
    profile: EvalProfile,
    market: Market,
    *,
    top: int,
    lex: np.ndarray,
    sem: np.ndarray,
) -> Ranking:
    if not profile.cvs or not market.rows or top <= 0:
        return Ranking("hybrid", [])
    per_cv = np.vstack(
        [_z(0.35 * lex[k] + 0.65 * sem[k]) for k in range(len(profile.cvs))]
    )
    score = per_cv.max(axis=0).astype(np.float64)
    candidates = [int(i) for i in np.argsort(-score)[:CANDIDATES]]
    adjusted = score.copy()
    for i in candidates:
        adjusted[i] -= level_penalty(profile.level, market.rows[i])
    candidates.sort(key=lambda i: -adjusted[i])
    order = diversify(candidates, adjusted, market, top=top)
    return Ranking("hybrid", order, _assign_cvs(profile, per_cv, order))


def rank_profile(
    profile: EvalProfile, market: Market, *, top: int = 30, embed=embed_texts
) -> Ranking:
    """Score each CV in both channels, then retrieve and diversify candidates."""
    if not profile.cvs or not market.rows or top <= 0:
        return Ranking("hybrid", [])
    lex = _per_cv(profile, market, lexical_scores)
    sem = _per_cv(profile, market, lambda cv, m: semantic_scores(cv, m, embed=embed))
    return hybrid(profile, market, top=top, lex=lex, sem=sem)
