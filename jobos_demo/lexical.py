"""Deterministic lexical retrieval: TF-IDF over the market, stdlib + numpy.

Two channels, both cosine over sublinear TF-IDF:

* BODY -- the whole CV against title + description;
* TITLE -- the CV's short lines (its headline and the positions it lists)
  against the job TITLE alone, which is where a posting names the profession.

No synonym list and no profession taxonomy: this is the "what do the words
say" baseline the semantic and hybrid methods have to beat.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

import numpy as np

_TOKEN = re.compile(r"[^\W_][\w+#.'\"-]*", re.UNICODE)
#: Function words only. Domain words ("data", "manager") stay: IDF weighs them.
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "our",
        "the",
        "this",
        "to",
        "we",
        "with",
        "you",
        "your",
        "will",
        "who",
        "what",
        "which",
        "all",
        "any",
        "can",
        "into",
        "per",
        "via",
        "not",
        "but",
        "more",
        "than",
        "such",
        "other",
        "about",
        "over",
        "under",
        "up",
        "out",
        "new",
        "also",
        "its",
        "their",
        "they",
        "them",
        "was",
        "were",
        "been",
        "being",
        "של",
        "את",
        "עם",
        "על",
        "או",
        "גם",
        "כל",
        "כי",
        "אם",
        "זה",
        "זו",
        "לא",
        "יש",
        "אנו",
        "אנחנו",
        "שלנו",
        "ב",
        "ל",
        "ה",
        "ו",
        "מ",
        "ש",
        "כ",
        "עד",
        "בין",
        "אשר",
        "הוא",
        "היא",
        "הם",
        "היום",
        "תוך",
        "לפחות",
        "יתרון",
        "חובה",
        "דרישות",
        "התפקיד",
        "משרה",
        "מלאה",
    ]
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text or "")).casefold()
    # Hebrew gendered forms "מנתח/ת", "מפתח.ת" are one word, not two.
    text = re.sub(r"(?<=[֐-׿])[/.](?:ת|ה|ית|ות|ים)\b", "", text)
    return text


def tokens(text: str) -> list[str]:
    out = []
    for token in _TOKEN.findall(normalize(text)):
        token = token.strip(".'\"-")
        if len(token) < 2 or token in _STOP or token.isdigit():
            continue
        out.append(token)
    return out


class TfidfIndex:
    """An inverted index of L2-normalised sublinear TF-IDF document vectors."""

    def __init__(self, documents: list[str]) -> None:
        counts = [Counter(tokens(doc)) for doc in documents]
        df: Counter = Counter()
        for c in counts:
            df.update(c.keys())
        n = len(documents)
        self.n = n
        self.vocab = {term: i for i, term in enumerate(sorted(df))}
        self.idf = np.array([math.log((1 + n) / (1 + df[t])) + 1 for t in sorted(df)])
        rows, cols, vals = [], [], []
        for doc_id, c in enumerate(counts):
            if not c:
                continue
            ids = np.fromiter((self.vocab[t] for t in c), dtype=np.int64, count=len(c))
            tf = np.fromiter(
                (1 + math.log(v) for v in c.values()), dtype=np.float64, count=len(c)
            )
            w = tf * self.idf[ids]
            w /= np.linalg.norm(w)
            rows.append(np.full(len(c), doc_id, dtype=np.int32))
            cols.append(ids)
            vals.append(w.astype(np.float32))
        rows_a = np.concatenate(rows) if rows else np.zeros(0, np.int32)
        cols_a = np.concatenate(cols) if cols else np.zeros(0, np.int64)
        vals_a = np.concatenate(vals) if vals else np.zeros(0, np.float32)
        order = np.argsort(cols_a, kind="stable")
        self._docs = rows_a[order]
        self._weights = vals_a[order]
        self._offsets = np.searchsorted(cols_a[order], np.arange(len(self.vocab) + 1))

    def query_vector(self, text: str) -> dict[int, float]:
        c = Counter(t for t in tokens(text) if t in self.vocab)
        if not c:
            return {}
        weights = {
            self.vocab[t]: (1 + math.log(v)) * self.idf[self.vocab[t]]
            for t, v in c.items()
        }
        norm = math.sqrt(sum(w * w for w in weights.values()))
        return {k: w / norm for k, w in weights.items()}

    def scores(self, text: str) -> np.ndarray:
        """Cosine similarity of `text` to every document."""
        out = np.zeros(self.n, dtype=np.float32)
        for term, weight in self.query_vector(text).items():
            lo, hi = self._offsets[term], self._offsets[term + 1]
            np.add.at(out, self._docs[lo:hi], self._weights[lo:hi] * weight)
        return out


def cv_short_lines(text: str, max_words: int = 8) -> list[str]:
    """Headline and position lines: the short lines of a CV that name roles.

    Section headings and contact lines carry no profession; they are dropped
    so that "Education" cannot match an Education Coordinator posting.
    """
    lines = []
    for raw in str(text).splitlines():
        line = re.sub(r"\(?\b(19|20)\d\d\b.*$", "", raw).strip(" ,-–|")
        words = line.split()
        if not words or len(words) > max_words:
            continue
        if normalize(line) in _HEADINGS or "@" in line or re.search(r"\d{3}", line):
            continue
        lines.append(line)
    return lines


_HEADINGS = frozenset(
    [
        "summary",
        "experience",
        "education",
        "skills",
        "projects",
        "profile",
        "languages",
        "contact",
        "תמצית",
        "ניסיון",
        "השכלה",
        "כישורים",
        "פרויקטים",
        "שפות",
        "פרופיל",
        "ניסיון",
        "תעסוקתי",
    ]
) | {"ניסיון תעסוקתי", "professional experience", "work experience"}
