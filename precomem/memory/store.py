"""Memory state ``M_t = (B_t, E_t, T_t)`` and its container classes."""

from __future__ import annotations

import json
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, Iterable, Iterator, List, Optional

from .items import EpisodicTrace, MemoryItem, MemoryType


class BeliefStore:
    """Editable belief store ``B_t``."""

    def __init__(self) -> None:
        self._items: "OrderedDict[str, MemoryItem]" = OrderedDict()

    def add(self, item: MemoryItem) -> None:
        item.clamp()
        self._items[item.item_id] = item

    def get(self, item_id: str) -> Optional[MemoryItem]:
        return self._items.get(item_id)

    def remove(self, item_id: str) -> Optional[MemoryItem]:
        return self._items.pop(item_id, None)

    def __contains__(self, item_id: str) -> bool:
        return item_id in self._items

    def __iter__(self) -> Iterator[MemoryItem]:
        return iter(self._items.values())

    def __len__(self) -> int:
        return len(self._items)

    def items(self) -> Iterable[MemoryItem]:
        return self._items.values()

    def facts(self) -> List[MemoryItem]:
        return [m for m in self._items.values() if m.mtype is MemoryType.FACT]

    def hypotheses(self) -> List[MemoryItem]:
        return [m for m in self._items.values() if m.mtype is MemoryType.HYPOTHESIS]

    def active(self, threshold: float = 0.1) -> List[MemoryItem]:
        return [m for m in self._items.values() if m.is_active(threshold)]

    def n_raw(self) -> int:
        return len(self._items)

    def n_eff(self) -> float:
        return float(sum(m.weight for m in self._items.values()))

    def serialize(self) -> List[Dict[str, Any]]:
        return [m.to_dict() for m in self._items.values()]


class EpisodicCache:
    """Immutable, fixed-capacity dialogue cache ``E_t``."""

    def __init__(self, capacity: int = 20000) -> None:
        self.capacity = capacity
        self._traces: Deque[EpisodicTrace] = deque(maxlen=capacity)
        self._index: Dict[str, EpisodicTrace] = {}

    def append(self, trace: EpisodicTrace) -> None:
        if len(self._traces) == self.capacity and self._traces:
            evicted = self._traces[0]
            self._index.pop(evicted.trace_id, None)
        self._traces.append(trace)
        self._index[trace.trace_id] = trace

    def get(self, trace_id: str) -> Optional[EpisodicTrace]:
        return self._index.get(trace_id)

    def __iter__(self) -> Iterator[EpisodicTrace]:
        return iter(self._traces)

    def __len__(self) -> int:
        return len(self._traces)

    def recent(self, n: int) -> List[EpisodicTrace]:
        if n <= 0:
            return []
        return list(self._traces)[-n:]


class TopicTable:
    """Optional topic table ``T_t`` used as a retrieval prior.

    Each topic stores a label and a centroid embedding. The probability
    ``p(z | x)`` from Eq. (18) is computed downstream by the retriever.
    """

    def __init__(self) -> None:
        self.labels: List[str] = []
        self._centroids: List[Any] = []  # list of np.ndarray
        self._counts: List[int] = []

    def add_or_update(self, label: str, embedding: Any) -> int:
        if label in self.labels:
            idx = self.labels.index(label)
            n = self._counts[idx]
            self._centroids[idx] = (
                self._centroids[idx] * n + embedding
            ) / (n + 1)
            self._counts[idx] = n + 1
            return idx
        self.labels.append(label)
        self._centroids.append(embedding)
        self._counts.append(1)
        return len(self.labels) - 1

    @property
    def centroids(self) -> List[Any]:
        return self._centroids

    def __len__(self) -> int:
        return len(self.labels)


@dataclass
class MemoryState:
    belief_store: BeliefStore = field(default_factory=BeliefStore)
    episodic_cache: EpisodicCache = field(default_factory=EpisodicCache)
    topic_table: TopicTable = field(default_factory=TopicTable)
    turn: int = 0

    def step(self) -> int:
        self.turn += 1
        return self.turn

    def snapshot(self) -> Dict[str, Any]:
        return {
            "turn": self.turn,
            "belief_store": self.belief_store.serialize(),
            "episodic_size": len(self.episodic_cache),
            "topic_table": list(self.topic_table.labels),
        }

    def dumps(self) -> str:
        return json.dumps(self.snapshot(), ensure_ascii=False)
