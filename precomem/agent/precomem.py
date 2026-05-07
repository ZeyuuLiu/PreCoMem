"""PreCoMem agent.

Implements the per-turn pipeline:

  Phase A  Memory Leveraging (deterministic)
    1. Retrieve(M_t, u_t) -> (C_t, s_t)
    2. y_t <- Respond(u_t, Q_{t-1}, C_t)

  Phase B  Reliability + Surprisal (deterministic)
    3. ρ_t  <- 1 - NormalizedEntropy(s_t)
    4. d_sem <- 0.5 (1 - cos(e(u_t), e(C_t)))
    5. d_conf <- max NLI(u_t, c(m))
    6. S_raw <- λ d_sem + (1-λ) d_conf
    7. x_t   <- ρ_t · S_raw

  Phase C  Regime-gated update (hybrid: agent + formula)
    Maintain  /  Profile  /  Correct

  Phase D  Hypothesis lifecycle + episodic write-back
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..memory.items import EpisodicTrace, MemoryItem, MemoryType
from ..memory.store import BeliefStore, EpisodicCache, MemoryState, TopicTable
from ..operators.correct import CorrectOperator
from ..operators.lifecycle import HypothesisLifecycle, LifecycleStats
from ..operators.maintain import MaintainOperator
from ..operators.profile import ProfileOperator
from ..retrieval.embedder import Embedder, get_embedder
from ..retrieval.retriever import RetrievalResult, Retriever
from ..surprisal.nli import NLIVerifier, get_nli_verifier
from ..surprisal.reliability import (
    contradiction_score,
    effective_surprisal as compute_effective_surprisal,
    raw_surprisal as compute_raw_surprisal,
    retrieval_reliability,
    semantic_deviation,
)
from ..utils.config import Config, load_config
from ..utils.logging import get_logger
from .llm import LLMClient, build_llm_client
from .prompts import RESPONSE_PROMPT


_LOGGER = get_logger("precomem.agent")


@dataclass
class TurnTrace:
    turn: int
    user_input: str
    response: str
    operator: str
    rho: float
    d_sem: float
    d_conf: float
    s_raw: float
    s_eff: float
    retrieved: List[Dict[str, Any]] = field(default_factory=list)
    operator_payload: Dict[str, Any] = field(default_factory=dict)
    lifecycle: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn": self.turn,
            "user": self.user_input,
            "response": self.response,
            "operator": self.operator,
            "rho": round(self.rho, 4),
            "d_sem": round(self.d_sem, 4),
            "d_conf": round(self.d_conf, 4),
            "s_raw": round(self.s_raw, 4),
            "s_eff": round(self.s_eff, 4),
            "retrieved": self.retrieved,
            "operator_payload": self.operator_payload,
            "lifecycle": self.lifecycle,
        }


class _AdaptiveThreshold:
    """Optional adaptive threshold personalisation."""

    def __init__(
        self,
        window: int,
        alpha: Sequence[float],
        low_range: Tuple[float, float],
        high_range: Tuple[float, float],
        ema: float,
        default_low: float,
        default_high: float,
    ) -> None:
        self.window = max(1, window)
        self.alpha = np.asarray(alpha, dtype=np.float64)
        self.alpha = self.alpha / max(self.alpha.sum(), 1e-9)
        self.low_min, self.low_max = low_range
        self.high_min, self.high_max = high_range
        self.ema = float(ema)
        self.theta_low = default_low
        self.theta_high = default_high
        self._actions: Deque[str] = deque(maxlen=self.window)
        self._lifespans: Deque[int] = deque(maxlen=self.window)
        self._eff_history: Deque[float] = deque(maxlen=self.window)

    def observe(self, action: str, s_eff: float) -> None:
        self._actions.append(action)
        self._eff_history.append(float(s_eff))

    def observe_lifespan(self, span: int) -> None:
        self._lifespans.append(int(max(0, span)))

    def update(self, l_ref: int = 50, gamma: float = 1.0) -> Tuple[float, float]:
        if not self._actions:
            return self.theta_low, self.theta_high
        n = len(self._actions)
        n_correct = sum(1 for a in self._actions if a == "CORRECT")
        psi_corr = 1.0 - n_correct / max(n, 1)
        avg_life = float(np.mean(self._lifespans)) if self._lifespans else l_ref
        psi_life = min(1.0, avg_life / max(l_ref, 1))
        var_eff = float(np.var(self._eff_history)) if self._eff_history else 0.0
        psi_var = float(np.exp(-gamma * var_eff))
        psi = float(np.dot(self.alpha, [psi_corr, psi_life, psi_var]))
        psi = float(min(max(psi, 0.0), 1.0))
        new_low = self.low_min + psi * (self.low_max - self.low_min)
        new_high = self.high_min + psi * (self.high_max - self.high_min)
        self.theta_low = (1.0 - self.ema) * self.theta_low + self.ema * new_low
        self.theta_high = (1.0 - self.ema) * self.theta_high + self.ema * new_high
        if self.theta_high <= self.theta_low + 1e-3:
            self.theta_high = self.theta_low + 0.05
        return self.theta_low, self.theta_high


class PreCoMem:
    """Predictive Cognitive Memory framework."""

    def __init__(
        self,
        config: Optional[Config] = None,
        llm_client: Optional[LLMClient] = None,
        embedder: Optional[Embedder] = None,
        nli_verifier: Optional[NLIVerifier] = None,
    ) -> None:
        self.config = config or load_config()
        self.llm = llm_client or build_llm_client(
            provider=self.config.backbone.provider,
            model=self.config.backbone.model,
            request_timeout=self.config.backbone.request_timeout,
            max_retries=self.config.backbone.max_retries,
            default_temperature=self.config.backbone.temperature,
            default_max_tokens=self.config.backbone.max_tokens,
        )
        self.embedder = embedder or get_embedder(
            provider=self.config.embedding.provider,
            model=self.config.embedding.model,
            device=self.config.embedding.device,
            max_seq_len=self.config.embedding.max_seq_len,
            batch_size=self.config.embedding.batch_size,
        )
        self.nli = nli_verifier or get_nli_verifier(
            model=self.config.nli.model,
            temperature=self.config.nli.temperature,
            device=self.config.nli.device,
            batch_size=self.config.nli.batch_size,
        )

        retrieval_cfg = self.config.retrieval
        self.retriever = Retriever(
            embedder=self.embedder,
            alpha_sem=retrieval_cfg.alpha.semantic,
            alpha_bm25=retrieval_cfg.alpha.bm25,
            alpha_topic=retrieval_cfg.alpha.topic,
            bm25_k1=retrieval_cfg.bm25_k1,
            bm25_b=retrieval_cfg.bm25_b,
            candidate_pool=retrieval_cfg.candidate_pool,
        )

        op_cfg = self.config.operators
        self.maintain = MaintainOperator(
            self.llm,
            eta_min=op_cfg.maintain.eta_min,
            eta_max=op_cfg.maintain.eta_max,
        )
        self.profile = ProfileOperator(
            self.llm,
            explicit_min=op_cfg.profile.explicit_min,
            explicit_max=op_cfg.profile.explicit_max,
            latent_min=op_cfg.profile.latent_min,
            latent_max=op_cfg.profile.latent_max,
        )
        self.correct = CorrectOperator(self.llm, beta=op_cfg.correct.beta)

        lifecycle_cfg = self.config.lifecycle
        self.lifecycle = HypothesisLifecycle(
            decay_gamma=lifecycle_cfg.decay_gamma,
            promote_threshold=lifecycle_cfg.promote_threshold,
            prune_threshold=lifecycle_cfg.hypothesis_prune,
            fact_optional_prune=lifecycle_cfg.fact_optional_prune,
        )

        gate_cfg = self.config.gate
        self.theta_low = float(gate_cfg.theta_low)
        self.theta_high = float(gate_cfg.theta_high)
        self.adaptive: Optional[_AdaptiveThreshold] = None
        if bool(gate_cfg.adaptive):
            self.adaptive = _AdaptiveThreshold(
                window=int(gate_cfg.adaptive_window),
                alpha=gate_cfg.adaptive_alpha,
                low_range=tuple(gate_cfg.adaptive_low_range),
                high_range=tuple(gate_cfg.adaptive_high_range),
                ema=float(gate_cfg.adaptive_ema),
                default_low=self.theta_low,
                default_high=self.theta_high,
            )

        self.lambda_mix = float(self.config.surprisal["lambda"])
        self.reliability_eps = float(self.config.surprisal.reliability_eps)
        self.top_k = int(retrieval_cfg.top_k)
        self.short_term_window = int(retrieval_cfg.short_term_window)
        self.episodic_capacity = int(retrieval_cfg.episodic_capacity)

        self.state = MemoryState(
            episodic_cache=EpisodicCache(capacity=self.episodic_capacity)
        )
        self.short_term: Deque[Tuple[str, str]] = deque(
            maxlen=self.short_term_window
        )
        self.history: List[TurnTrace] = []

    # -- public API ---------------------------------------------------
    def reset(self) -> None:
        self.state = MemoryState(
            episodic_cache=EpisodicCache(capacity=self.episodic_capacity)
        )
        self.short_term.clear()
        self.history.clear()
        if self.adaptive is not None:
            self.adaptive.theta_low = self.theta_low
            self.adaptive.theta_high = self.theta_high

    def chat(
        self,
        user_input: str,
        update_memory: bool = True,
        return_trace: bool = False,
    ) -> str | TurnTrace:
        trace = self.step(user_input=user_input, update_memory=update_memory)
        return trace if return_trace else trace.response

    def query(self, question: str, top_k: Optional[int] = None) -> str:
        """Read-only retrieval-augmented query (no memory write)."""
        retrieval = self.retriever.retrieve(
            user_input=question,
            belief_store=self.state.belief_store,
            episodic_cache=self.state.episodic_cache,
            topic_table=self.state.topic_table,
            top_k=top_k or self.top_k,
        )
        prompt = RESPONSE_PROMPT.format(
            short_term_window=self._format_short_term(),
            retrieved_beliefs=self._format_beliefs(retrieval),
            episodic_excerpts=self._format_traces(retrieval),
            user_input=question,
        )
        return self.llm.complete(prompt=prompt).text.strip()

    def ingest_episode(self, user: str, assistant: str) -> EpisodicTrace:
        """Bulk-load an existing dialogue turn without LLM calls.

        Only writes to the episodic cache. Useful for seeding from
        offline logs when you do not want to evolve the belief store.
        """
        self.state.step()
        trace = self._write_episode(user_input=user, response=assistant)
        return trace

    def observe(
        self,
        user: str,
        assistant: Optional[str] = None,
        update_memory: bool = True,
    ) -> TurnTrace:
        """Replay a recorded turn through the full memory pipeline.

        Differs from :meth:`step` in that the assistant response is
        *given* (e.g. taken from a recorded benchmark dialogue) rather
        than generated. This avoids the response-generation LLM call
        during evaluation while still triggering the
        MAINTAIN/PROFILE/CORRECT loop on the user input.
        """
        if assistant is None:
            return self.step(user_input=user, update_memory=update_memory)

        turn = self.state.step()

        retrieval = self.retriever.retrieve(
            user_input=user,
            belief_store=self.state.belief_store,
            episodic_cache=self.state.episodic_cache,
            topic_table=self.state.topic_table,
            top_k=self.top_k,
        )

        rho = retrieval_reliability(retrieval.scores, eps=self.reliability_eps)
        norm_scores = self.retriever.normalize_scores(
            retrieval.scores, eps=self.reliability_eps
        )
        if retrieval.n > 0:
            user_emb = self.embedder.encode([user])[0]
            d_sem = semantic_deviation(user_emb, retrieval.items, norm_scores)
        else:
            d_sem = 0.0
        d_conf, _ = contradiction_score(user, retrieval.items, self.nli)
        s_raw = compute_raw_surprisal(d_sem, d_conf, lam=self.lambda_mix)
        s_eff = compute_effective_surprisal(rho, s_raw)

        operator_name = "NONE"
        operator_payload: Dict[str, Any] = {}
        if update_memory:
            theta_low, theta_high = self._current_thresholds()
            if retrieval.n == 0 and user.strip():
                operator_name = "PROFILE"
                operator_payload = self.profile(
                    user_input=user,
                    retrieval=retrieval,
                    effective_surprisal=max(s_eff, theta_low + 1e-3),
                    belief_store=self.state.belief_store,
                    turn=turn,
                )
            elif s_eff <= theta_low:
                operator_name = "MAINTAIN"
                operator_payload = self.maintain(
                    user_input=user,
                    retrieval=retrieval,
                    effective_surprisal=s_eff,
                    belief_store=self.state.belief_store,
                    turn=turn,
                )
            elif s_eff <= theta_high:
                operator_name = "PROFILE"
                operator_payload = self.profile(
                    user_input=user,
                    retrieval=retrieval,
                    effective_surprisal=s_eff,
                    belief_store=self.state.belief_store,
                    turn=turn,
                )
            else:
                operator_name = "CORRECT"
                operator_payload = self.correct(
                    user_input=user,
                    retrieval=retrieval,
                    effective_surprisal=s_eff,
                    belief_store=self.state.belief_store,
                    turn=turn,
                )

        protected_ids = self._reinforced_ids(operator_name, operator_payload)
        lifecycle_stats = self.lifecycle.step(
            self.state.belief_store, turn, protected_ids=protected_ids
        )

        trace_obj = self._write_episode(user_input=user, response=assistant)
        self._link_provenance(operator_name, operator_payload, trace_obj)
        self.short_term.append((user, assistant))

        if self.adaptive is not None:
            self.adaptive.observe(operator_name, s_eff)

        retrieved_summary = [
            {
                "id": m.item_id,
                "type": m.mtype.value,
                "weight": round(m.weight, 4),
                "score": round(score, 4),
                "content": m.content,
            }
            for m, score in zip(retrieval.items, retrieval.scores)
        ]
        trace = TurnTrace(
            turn=turn,
            user_input=user,
            response=assistant,
            operator=operator_name,
            rho=rho,
            d_sem=d_sem,
            d_conf=d_conf,
            s_raw=s_raw,
            s_eff=s_eff,
            retrieved=retrieved_summary,
            operator_payload=self._summarize_payload(operator_name, operator_payload),
            lifecycle=lifecycle_stats.__dict__,
        )
        self.history.append(trace)
        return trace

    # -- core per-turn pipeline --------------------------------------
    def step(self, user_input: str, update_memory: bool = True) -> TurnTrace:
        turn = self.state.step()

        # Phase A: Memory Leveraging
        retrieval = self.retriever.retrieve(
            user_input=user_input,
            belief_store=self.state.belief_store,
            episodic_cache=self.state.episodic_cache,
            topic_table=self.state.topic_table,
            top_k=self.top_k,
        )
        response = self._respond(user_input=user_input, retrieval=retrieval)

        # Phase B: Reliability + Surprisal
        rho = retrieval_reliability(retrieval.scores, eps=self.reliability_eps)
        norm_scores = self.retriever.normalize_scores(
            retrieval.scores, eps=self.reliability_eps
        )
        if retrieval.n > 0:
            user_emb = self.embedder.encode([user_input])[0]
            d_sem = semantic_deviation(user_emb, retrieval.items, norm_scores)
        else:
            d_sem = 0.0
        d_conf, _per_item_pi = contradiction_score(
            user_input, retrieval.items, self.nli
        )
        s_raw = compute_raw_surprisal(d_sem, d_conf, lam=self.lambda_mix)
        s_eff = compute_effective_surprisal(rho, s_raw)

        # Phase C: Regime-gated update
        operator_name = "NONE"
        operator_payload: Dict[str, Any] = {}
        if update_memory:
            theta_low, theta_high = self._current_thresholds()
            # Cold-start bootstrap: with an empty belief store there is no
            # prediction to compare against, so the per-turn loss is
            # undefined. We route to PROFILE so that early observations
            # accumulate as low-confidence hypotheses (the "waiting room")
            # instead of being silently dropped.
            if retrieval.n == 0 and user_input.strip():
                operator_name = "PROFILE"
                operator_payload = self.profile(
                    user_input=user_input,
                    retrieval=retrieval,
                    effective_surprisal=max(s_eff, theta_low + 1e-3),
                    belief_store=self.state.belief_store,
                    turn=turn,
                )
            elif s_eff <= theta_low:
                operator_name = "MAINTAIN"
                operator_payload = self.maintain(
                    user_input=user_input,
                    retrieval=retrieval,
                    effective_surprisal=s_eff,
                    belief_store=self.state.belief_store,
                    turn=turn,
                )
            elif s_eff <= theta_high:
                operator_name = "PROFILE"
                operator_payload = self.profile(
                    user_input=user_input,
                    retrieval=retrieval,
                    effective_surprisal=s_eff,
                    belief_store=self.state.belief_store,
                    turn=turn,
                )
            else:
                operator_name = "CORRECT"
                operator_payload = self.correct(
                    user_input=user_input,
                    retrieval=retrieval,
                    effective_surprisal=s_eff,
                    belief_store=self.state.belief_store,
                    turn=turn,
                )

        # Phase D: lifecycle + episodic write-back
        protected_ids = self._reinforced_ids(operator_name, operator_payload)
        lifecycle_stats = self.lifecycle.step(
            self.state.belief_store, turn, protected_ids=protected_ids
        )

        trace_obj: Optional[EpisodicTrace] = None
        if update_memory:
            trace_obj = self._write_episode(
                user_input=user_input, response=response
            )
            self._link_provenance(operator_name, operator_payload, trace_obj)

        self.short_term.append((user_input, response))

        if self.adaptive is not None:
            self.adaptive.observe(operator_name, s_eff)

        retrieved_summary = [
            {
                "id": m.item_id,
                "type": m.mtype.value,
                "weight": round(m.weight, 4),
                "score": round(score, 4),
                "content": m.content,
            }
            for m, score in zip(retrieval.items, retrieval.scores)
        ]
        trace = TurnTrace(
            turn=turn,
            user_input=user_input,
            response=response,
            operator=operator_name,
            rho=rho,
            d_sem=d_sem,
            d_conf=d_conf,
            s_raw=s_raw,
            s_eff=s_eff,
            retrieved=retrieved_summary,
            operator_payload=self._summarize_payload(operator_name, operator_payload),
            lifecycle=lifecycle_stats.__dict__,
        )
        self.history.append(trace)
        return trace

    # -- helpers ------------------------------------------------------
    def _current_thresholds(self) -> Tuple[float, float]:
        if self.adaptive is None:
            return self.theta_low, self.theta_high
        return self.adaptive.update()

    def _reinforced_ids(
        self, operator: str, payload: Dict[str, Any]
    ) -> List[str]:
        if operator != "MAINTAIN":
            return []
        ids: List[str] = []
        for u in payload.get("updates", []):
            mid = u.get("id")
            if isinstance(mid, str):
                ids.append(mid)
        return ids

    def _summarize_payload(
        self, operator: str, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        if operator == "MAINTAIN":
            return {
                "updates": payload.get("updates", []),
                "refinements": payload.get("refinements", []),
            }
        if operator == "PROFILE":
            hyp: Optional[MemoryItem] = payload.get("hypothesis")
            return {
                "hypothesis": hyp.to_dict() if hyp is not None else None,
                "classification": payload.get("classification"),
                "initial_weight": payload.get("initial_weight"),
            }
        if operator == "CORRECT":
            new_fact: Optional[MemoryItem] = payload.get("new_fact")
            return {
                "updates": payload.get("updates", []),
                "diagnosis": payload.get("diagnosis", ""),
                "new_fact": new_fact.to_dict() if new_fact is not None else None,
            }
        return {}

    def _respond(
        self, user_input: str, retrieval: RetrievalResult
    ) -> str:
        prompt = RESPONSE_PROMPT.format(
            short_term_window=self._format_short_term(),
            retrieved_beliefs=self._format_beliefs(retrieval),
            episodic_excerpts=self._format_traces(retrieval),
            user_input=user_input,
        )
        return self.llm.complete(prompt=prompt).text.strip()

    def _format_short_term(self) -> str:
        if not self.short_term:
            return "(no prior turns)"
        lines = []
        for u, a in self.short_term:
            lines.append(f"User: {u}\nAssistant: {a}")
        return "\n\n".join(lines)

    def _format_beliefs(self, retrieval: RetrievalResult) -> str:
        if retrieval.n == 0:
            return "(no relevant beliefs retrieved)"
        lines = []
        for m, score in zip(retrieval.items, retrieval.scores):
            lines.append(
                f"- type={m.mtype.value} content=\"{m.content}\""
            )
        return "\n".join(lines)

    def _format_traces(self, retrieval: RetrievalResult) -> str:
        if not retrieval.traces:
            return "(no episodic excerpts available)"
        lines = []
        for t in retrieval.traces[:8]:
            lines.append(
                f"[turn {t.turn}] user={t.user!r} assistant={t.assistant!r}"
            )
        return "\n".join(lines)

    def _write_episode(self, user_input: str, response: str) -> EpisodicTrace:
        turn = self.state.turn
        trace = EpisodicTrace(
            trace_id=f"E_{turn:06d}",
            turn=turn,
            user=user_input,
            assistant=response,
        )
        # Embed lazily on first retrieval-time use; cheap upfront for short text.
        try:
            trace.embedding = self.embedder.encode([trace.text])[0]
        except Exception:  # pragma: no cover
            trace.embedding = None
        self.state.episodic_cache.append(trace)
        return trace

    def _link_provenance(
        self,
        operator: str,
        payload: Dict[str, Any],
        trace: Optional[EpisodicTrace],
    ) -> None:
        if trace is None:
            return
        if operator == "PROFILE":
            hyp: Optional[MemoryItem] = payload.get("hypothesis")
            if hyp is not None:
                hyp.sources.append(trace.trace_id)
        elif operator == "MAINTAIN":
            for upd in payload.get("updates", []):
                mid = upd.get("id")
                item = self.state.belief_store.get(mid)
                if item is not None and trace.trace_id not in item.sources:
                    item.sources.append(trace.trace_id)
        elif operator == "CORRECT":
            new_fact: Optional[MemoryItem] = payload.get("new_fact")
            if new_fact is not None:
                new_fact.sources.append(trace.trace_id)

    # -- inspection ---------------------------------------------------
    def snapshot(self) -> Dict[str, Any]:
        return self.state.snapshot()

    def dump_history(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            for tr in self.history:
                f.write(json.dumps(tr.to_dict(), ensure_ascii=False) + "\n")
