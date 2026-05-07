"""Reliability ``ρ_t``, raw surprisal ``S_raw`` and effective surprisal ``S_eff``.

These three closed-form steps (Eqs. (3), (4), (5), (19), (20), (22))
are the deterministic core of Phase 2 and feed the regime-gate in
Eq. (6).
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..memory.items import MemoryItem
from ..retrieval.embedder import cosine_sim
from ..retrieval.retriever import RetrievalResult


def _smoothed_normalize(scores: Sequence[float], eps: float = 1e-9) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return s
    s = s + eps
    total = s.sum()
    if total <= 0:
        return np.full_like(s, 1.0 / s.size)
    return s / total


def retrieval_reliability(scores: Sequence[float], eps: float = 1e-9) -> float:
    """Eq. (3): ρ_t = 1 - H_t."""
    s = _smoothed_normalize(scores, eps=eps)
    if s.size == 0:
        return 0.0
    denom = math.log(max(s.size, 2))
    if denom <= 0:
        return 0.0
    h_t = -float(np.sum(s * np.log(np.maximum(s, eps)))) / denom
    h_t = max(0.0, min(1.0, h_t))
    return 1.0 - h_t


def semantic_deviation(
    user_emb: np.ndarray,
    items: Sequence[MemoryItem],
    norm_scores: Sequence[float],
) -> float:
    """Eq. (19) + (20)."""
    if not items:
        return 0.0
    item_embs = np.stack(
        [np.asarray(m.embedding, dtype=np.float32) for m in items], axis=0
    )
    weights = np.asarray(norm_scores, dtype=np.float64).reshape(-1, 1)
    if weights.sum() <= 0:
        weights = np.full_like(weights, 1.0 / len(items))
    weighted = (item_embs.astype(np.float64) * weights).sum(axis=0)
    cos = float(cosine_sim(user_emb[None, :], weighted[None, :])[0][0])
    return float(0.5 * (1.0 - cos))


def contradiction_score(
    user_input: str,
    items: Sequence[MemoryItem],
    nli_verifier,
) -> Tuple[float, List[float]]:
    """Eq. (21) + (22): per-item πt and the max-statistic d_conf."""
    if not items:
        return 0.0, []
    pairs = [(m.content, user_input) for m in items]
    per_item = nli_verifier.contradict_batch(pairs)
    if not per_item:
        return 0.0, []
    return float(max(per_item)), per_item


def raw_surprisal(d_sem: float, d_conf: float, lam: float = 0.5) -> float:
    """Eq. (4): S_raw = λ d_sem + (1 - λ) d_conf."""
    lam = float(min(max(lam, 0.0), 1.0))
    s = lam * float(d_sem) + (1.0 - lam) * float(d_conf)
    return float(min(max(s, 0.0), 1.0))


def effective_surprisal(rho: float, s_raw: float) -> float:
    """Eq. (5): S_eff = ρ_t · S_raw."""
    val = float(rho) * float(s_raw)
    return float(min(max(val, 0.0), 1.0))
