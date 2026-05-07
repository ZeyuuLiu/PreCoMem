"""Confidence-modulated tri-signal retriever.

For each candidate ``m`` in the merged candidate pool ``P_t`` we compute
three normalised relevance signals
``s_sem``, ``s_fact (= BM25)``, ``s_topic`` and combine them into a
confidence-modulated score

    s(u, m) = w_t(m) * (alpha_sem * s_sem + alpha_bm25 * s_fact + alpha_topic * s_topic).

The Top-K items, with their raw scores ``s_t``, are returned for both the
response generator and the surprisal computation downstream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..memory.items import EpisodicTrace, MemoryItem
from ..memory.store import BeliefStore, EpisodicCache, TopicTable
from .bm25 import BM25Scorer
from .embedder import Embedder, cosine_sim, softmax


@dataclass
class RetrievalResult:
    items: List[MemoryItem] = field(default_factory=list)
    scores: List[float] = field(default_factory=list)
    semantic: List[float] = field(default_factory=list)
    bm25: List[float] = field(default_factory=list)
    topic: List[float] = field(default_factory=list)
    traces: List[EpisodicTrace] = field(default_factory=list)
    candidates: int = 0

    @property
    def n(self) -> int:
        return len(self.items)

    def texts(self) -> List[str]:
        return [m.content for m in self.items]


class Retriever:
    """Implements Eqs. (1), (16)–(18)."""

    def __init__(
        self,
        embedder: Embedder,
        alpha_sem: float = 0.4,
        alpha_bm25: float = 0.4,
        alpha_topic: float = 0.2,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        candidate_pool: int = 100,
        eps: float = 1e-9,
    ) -> None:
        total = alpha_sem + alpha_bm25 + alpha_topic
        if total <= 0:
            raise ValueError("alpha weights must sum to a positive value")
        self.alpha = np.array(
            [alpha_sem / total, alpha_bm25 / total, alpha_topic / total],
            dtype=np.float64,
        )
        self.embedder = embedder
        self.bm25 = BM25Scorer(k1=bm25_k1, b=bm25_b)
        self.candidate_pool = candidate_pool
        self.eps = eps

    # -- lazy embedding helpers --------------------------------------
    def _ensure_item_embedding(self, item: MemoryItem) -> np.ndarray:
        if item.embedding is None:
            item.embedding = self.embedder.encode([item.content])[0]
        return np.asarray(item.embedding, dtype=np.float32)

    def _ensure_trace_embedding(self, trace: EpisodicTrace) -> np.ndarray:
        if trace.embedding is None:
            trace.embedding = self.embedder.encode([trace.text])[0]
        return np.asarray(trace.embedding, dtype=np.float32)

    # -- topic prior --------------------------------------------------
    def _topic_distribution(
        self, query_emb: np.ndarray, topic_table: TopicTable
    ) -> Optional[np.ndarray]:
        if len(topic_table) == 0:
            return None
        centroids = np.stack(topic_table.centroids, axis=0)
        sims = cosine_sim(query_emb, centroids)[0]
        return softmax(sims)

    # -- main retrieval ----------------------------------------------
    def retrieve(
        self,
        user_input: str,
        belief_store: BeliefStore,
        episodic_cache: EpisodicCache,
        topic_table: Optional[TopicTable],
        top_k: int = 10,
        short_term_excerpts: Optional[Sequence[str]] = None,
    ) -> RetrievalResult:
        if len(belief_store) == 0:
            return RetrievalResult()

        items: List[MemoryItem] = list(belief_store.items())
        contents = [m.content for m in items]
        if not contents:
            return RetrievalResult()

        query_emb = self.embedder.encode([user_input])[0]
        item_embs = np.stack([self._ensure_item_embedding(m) for m in items], axis=0)
        sem_sims = cosine_sim(query_emb[None, :], item_embs)[0]
        sem_scores = (sem_sims + 1.0) / 2.0
        sem_scores = np.clip(sem_scores, 0.0, 1.0)

        self.bm25.fit(contents)
        bm25_scores = np.asarray(self.bm25.normalize(self.bm25.score(user_input)))

        topic_scores = np.zeros(len(items), dtype=np.float64)
        if topic_table is not None and len(topic_table) > 0:
            topic_dist = self._topic_distribution(query_emb, topic_table)
            if topic_dist is not None:
                for i, m in enumerate(items):
                    if m.topic and m.topic in topic_table.labels:
                        idx = topic_table.labels.index(m.topic)
                        topic_scores[i] = float(topic_dist[idx])

        weights = np.asarray(
            [m.weight for m in items], dtype=np.float64
        )
        relevance = (
            self.alpha[0] * sem_scores
            + self.alpha[1] * bm25_scores
            + self.alpha[2] * topic_scores
        )
        combined = weights * relevance

        if combined.size == 0:
            return RetrievalResult(candidates=len(items))

        top_n = min(top_k, len(items))
        order = np.argsort(-combined)[: max(self.candidate_pool, top_n)]

        selected_idx = order[:top_n]
        result = RetrievalResult(
            items=[items[i] for i in selected_idx],
            scores=[float(combined[i]) for i in selected_idx],
            semantic=[float(sem_scores[i]) for i in selected_idx],
            bm25=[float(bm25_scores[i]) for i in selected_idx],
            topic=[float(topic_scores[i]) for i in selected_idx],
            candidates=len(items),
        )

        # Linked episodic provenance (not used in Top-K ranking).
        seen_trace_ids: set = set()
        for m in result.items:
            for sid in m.sources:
                trace = episodic_cache.get(sid)
                if trace is not None and trace.trace_id not in seen_trace_ids:
                    seen_trace_ids.add(trace.trace_id)
                    result.traces.append(trace)
        return result

    @staticmethod
    def normalize_scores(scores: Sequence[float], eps: float = 1e-9) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float64)
        total = s.sum() + eps * len(s)
        if total <= 0:
            return np.full_like(s, 1.0 / max(len(s), 1))
        return (s + eps) / total
