"""Hypothesis lifecycle (Eq. 9 + promotion/pruning).

For every ``HYPOTHESIS`` belief we apply

    w_t(h) <- w_t(h) * exp(-γ · Δt)

where ``Δt`` is the number of turns since ``h`` was created (or since the
last reinforcement). When ``w_t`` crosses ``τ_promote`` (default ``0.80``)
we one-way promote the hypothesis to a ``FACT``. When ``w_t`` falls below
the prune threshold (default ``0.10``) we remove it. ``FACT`` items are
*not* directly deleted; outdated facts are softly decayed by CORRECT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import math

from ..memory.items import MemoryItem, MemoryType
from ..memory.store import BeliefStore


@dataclass
class LifecycleStats:
    decayed: int = 0
    promoted: int = 0
    pruned: int = 0
    fact_pruned: int = 0


class HypothesisLifecycle:
    def __init__(
        self,
        decay_gamma: float = 0.05,
        promote_threshold: float = 0.80,
        prune_threshold: float = 0.10,
        fact_optional_prune: Optional[float] = None,
        skip_recently_updated: int = 1,
    ) -> None:
        self.decay_gamma = float(decay_gamma)
        self.promote_threshold = float(promote_threshold)
        self.prune_threshold = float(prune_threshold)
        self.fact_optional_prune = (
            float(fact_optional_prune) if fact_optional_prune else None
        )
        self.skip_recently_updated = int(skip_recently_updated)

    def step(
        self,
        belief_store: BeliefStore,
        turn: int,
        protected_ids: Optional[List[str]] = None,
    ) -> LifecycleStats:
        protected = set(protected_ids or [])
        stats = LifecycleStats()
        to_delete: List[str] = []

        for item in list(belief_store.items()):
            if item.mtype is MemoryType.HYPOTHESIS:
                # 1. Promotion check first: if a hypothesis already crossed
                #    τ_promote on this turn (e.g. just reinforced), commit it.
                if item.weight >= self.promote_threshold:
                    item.mtype = MemoryType.FACT
                    item.last_updated_turn = turn
                    item.metadata["promoted_at_turn"] = turn
                    stats.promoted += 1
                    continue

                # 2. Otherwise apply Eq. (9) decay if the hypothesis was not
                #    reinforced this turn and is past the grace window.
                if item.item_id in protected or item.decay_protection:
                    pass
                else:
                    delta_t = max(0, turn - item.last_updated_turn)
                    if delta_t >= self.skip_recently_updated:
                        item.weight *= math.exp(-self.decay_gamma * delta_t)
                        item.clamp()
                        stats.decayed += 1

                # 3. Prune low-confidence hypotheses.
                if item.weight < self.prune_threshold:
                    to_delete.append(item.item_id)

            elif item.mtype is MemoryType.FACT:
                if (
                    self.fact_optional_prune is not None
                    and item.weight < self.fact_optional_prune
                ):
                    to_delete.append(item.item_id)

        for mid in to_delete:
            removed = belief_store.remove(mid)
            if removed is None:
                continue
            if removed.mtype is MemoryType.HYPOTHESIS:
                stats.pruned += 1
            else:
                stats.fact_pruned += 1

        return stats
