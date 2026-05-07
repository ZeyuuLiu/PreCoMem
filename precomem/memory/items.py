"""Memory primitives.

A ``MemoryItem`` corresponds to a node in the belief store ``B_t``: it
carries natural-language content, a typed lifecycle state
(``FACT`` / ``HYPOTHESIS``), an operational support score
``w_t(m) ∈ [0, 1]``, and metadata used by retrieval (embeddings, topic
labels, entities, timestamps, and source pointers into the episodic cache
``E_t``).

Episodic traces are stored separately as ``EpisodicTrace`` objects, are
fixed at ``w(e) ≡ 1``, and act as immutable provenance hooks.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class MemoryType(str, Enum):
    FACT = "FACT"
    HYPOTHESIS = "HYPOTHESIS"


@dataclass
class EpisodicTrace:
    """An immutable record of a single dialogue turn.

    The episodic cache only acts as provenance and exact-recall storage;
    confidence-weighted Top-K ranking does not consume episodic traces.
    """

    trace_id: str
    turn: int
    user: str
    assistant: str
    timestamp: float = field(default_factory=time.time)
    speaker_meta: Optional[Dict[str, Any]] = None
    embedding: Optional[Any] = None  # numpy array; assigned lazily

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "trace_id": self.trace_id,
            "turn": self.turn,
            "user": self.user,
            "assistant": self.assistant,
            "timestamp": self.timestamp,
        }
        if self.speaker_meta:
            d["speaker_meta"] = self.speaker_meta
        return d

    @property
    def text(self) -> str:
        if self.assistant:
            return f"User: {self.user}\nAssistant: {self.assistant}"
        return self.user


@dataclass
class MemoryItem:
    """A typed belief node in ``B_t``.

    Attributes
    ----------
    content : str
        Natural-language proposition shown to the response model.
    mtype : MemoryType
        ``FACT`` for committed beliefs; ``HYPOTHESIS`` for tentative
        guesses written by PROFILE.
    weight : float
        Operational support score ``w_t(m) ∈ [0, 1]``.
    decay_protection : bool
        Hypotheses written from explicit-event evidence opt out of
        time-based decay (Eq. 9) per the Profile-Agent rubric.
    sources : list[str]
        Trace IDs in ``E_t`` that support this item.
    classification : str | None
        ``"explicit_event"`` or ``"latent_inference"`` for hypotheses;
        ``None`` for facts.
    keywords : list[str]
        Optional discriminative keywords, used by the retrieval BM25 fall
        back when the embedding model is unavailable.
    """

    content: str
    mtype: MemoryType = MemoryType.FACT
    weight: float = 0.5
    item_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_turn: int = 0
    last_updated_turn: int = 0
    sources: List[str] = field(default_factory=list)
    decay_protection: bool = False
    classification: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    topic: Optional[str] = None
    deprecated: bool = False
    embedding: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def clamp(self) -> None:
        if self.weight < 0.0:
            self.weight = 0.0
        elif self.weight > 1.0:
            self.weight = 1.0

    def is_active(self, threshold: float = 0.1) -> bool:
        return self.weight >= threshold and not self.deprecated

    def to_dict(self, include_embedding: bool = False) -> Dict[str, Any]:
        d = {
            "item_id": self.item_id,
            "content": self.content,
            "type": self.mtype.value,
            "weight": round(float(self.weight), 4),
            "created_turn": self.created_turn,
            "last_updated_turn": self.last_updated_turn,
            "sources": list(self.sources),
            "decay_protection": self.decay_protection,
            "classification": self.classification,
            "keywords": list(self.keywords),
            "topic": self.topic,
            "deprecated": self.deprecated,
            "metadata": dict(self.metadata),
        }
        if include_embedding and self.embedding is not None:
            d["embedding"] = list(self.embedding)
        return d
