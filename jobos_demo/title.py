"""Milestone 3: conservative title normalization for comparison/dedupe.

Never removes words (seniority, role qualifiers, etc). Only normalizes
whitespace, casing, unicode form, and obvious punctuation-character variants.
"""

from __future__ import annotations

import re
import unicodedata

# Visually-equivalent punctuation collapsed to one canonical character.
# Deliberately narrow: only characters that are unambiguous stand-ins for the
# canonical one, never characters that could carry distinct meaning.
_DASH_VARIANTS = "‐‑‒–—―−"  # hyphen/en/em/figure dash, minus
_QUOTE_VARIANTS = "‘’ʼ′"  # curly single quotes, modifier apostrophe, prime
_PUNCT_TABLE = str.maketrans(
    {**{c: "-" for c in _DASH_VARIANTS}, **{c: "'" for c in _QUOTE_VARIANTS}}
)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_title(title: str) -> str:
    normalized = unicodedata.normalize("NFKC", title)
    normalized = normalized.translate(_PUNCT_TABLE)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized.casefold()
