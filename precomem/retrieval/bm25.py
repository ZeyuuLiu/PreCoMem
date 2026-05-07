"""Lightweight BM25 scorer used by the lexical leg of the tri-signal score.

We re-build the BM25 index whenever the candidate pool changes; the cost
is negligible compared to the embedding / NLI calls and avoids stale
statistics under a self-evolving belief store.
"""

from __future__ import annotations

import math
import re
from typing import Dict, Iterable, List, Sequence

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\u4e00-\u9fff]+")


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class BM25Scorer:
    """Standard Okapi BM25 with corpus rebuild support."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25) -> None:
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self._docs: List[List[str]] = []
        self._df: Dict[str, int] = {}
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 0.0

    def fit(self, documents: Sequence[str]) -> None:
        self._docs = [tokenize(d) for d in documents]
        if not self._docs:
            self._df, self._idf, self._avgdl = {}, {}, 0.0
            return
        self._avgdl = sum(len(d) for d in self._docs) / max(len(self._docs), 1)
        df: Dict[str, int] = {}
        for doc in self._docs:
            for tok in set(doc):
                df[tok] = df.get(tok, 0) + 1
        n = len(self._docs)
        idf: Dict[str, float] = {}
        for tok, f in df.items():
            idf_val = math.log((n - f + 0.5) / (f + 0.5) + 1.0)
            idf[tok] = max(idf_val, self.epsilon)
        self._df, self._idf = df, idf

    def score(self, query: str) -> List[float]:
        q_tokens = tokenize(query)
        if not q_tokens or not self._docs:
            return [0.0] * len(self._docs)
        scores: List[float] = []
        k1, b, avgdl = self.k1, self.b, max(self._avgdl, 1.0)
        for doc in self._docs:
            dl = len(doc) or 1
            tf: Dict[str, int] = {}
            for tok in doc:
                tf[tok] = tf.get(tok, 0) + 1
            s = 0.0
            for q in q_tokens:
                if q not in self._idf:
                    continue
                f = tf.get(q, 0)
                if f == 0:
                    continue
                idf = self._idf[q]
                denom = f + k1 * (1 - b + b * dl / avgdl)
                s += idf * f * (k1 + 1) / denom
            scores.append(s)
        return scores

    def normalize(self, scores: Iterable[float], eps: float = 1e-9) -> List[float]:
        scores = list(scores)
        if not scores:
            return scores
        m = max(scores) + eps
        if m <= 0:
            return [0.0 for _ in scores]
        return [s / m for s in scores]
