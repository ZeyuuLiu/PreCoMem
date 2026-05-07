"""Aggregate metrics with cross-seed standard deviation and bootstrap CIs."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if arr.size > 1 else 0.0


def bootstrap_ci(
    values: Sequence[float],
    confidence: float = 0.95,
    n_iter: int = 1000,
    seed: int = 1234,
) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    boot = np.array(
        [arr[rng.integers(0, n, size=n)].mean() for _ in range(n_iter)]
    )
    lo = float(np.percentile(boot, (1 - confidence) / 2 * 100))
    hi = float(np.percentile(boot, (1 + confidence) / 2 * 100))
    return lo, hi


def category_accuracy(records: Iterable[Dict]) -> Dict[str, float]:
    by_cat: Dict[str, List[float]] = {}
    for r in records:
        cat = r.get("category") or "overall"
        by_cat.setdefault(cat, []).append(float(r.get("score", 0.0)))
    return {k: float(np.mean(v)) * 100 for k, v in by_cat.items() if v}
