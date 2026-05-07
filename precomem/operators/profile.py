"""PROFILE operator (Eq. 8).

PROFILE writes a low-confidence ``HYPOTHESIS`` belief whose initial
weight is

    w_0(h) = w_min^c + σ(x_t) (w_max^c - w_min^c),

with ``c ∈ {EXPLICIT, LATENT}`` returned by the Profile-Agent and
``σ(x) = 1/(1 + exp(-x))``. ``EXPLICIT`` events use the (0.60, 0.70]
band; ``LATENT`` inferences use [0.50, 0.59].
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import numpy as np

from ..agent.llm import LLMClient
from ..agent.prompts import PROFILE_AGENT_PROMPT
from ..memory.items import MemoryItem, MemoryType
from ..memory.store import BeliefStore
from ..retrieval.retriever import RetrievalResult


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _format_context(retrieval: RetrievalResult) -> str:
    if retrieval.n == 0:
        return "(no relevant prior beliefs retrieved)"
    lines = []
    for m, score in zip(retrieval.items, retrieval.scores):
        lines.append(
            f"- id={m.item_id} type={m.mtype.value} weight={m.weight:.2f} "
            f"score={score:.3f} content=\"{m.content}\""
        )
    return "\n".join(lines)


class ProfileOperator:
    def __init__(
        self,
        llm_client: LLMClient,
        explicit_min: float = 0.60,
        explicit_max: float = 0.70,
        latent_min: float = 0.50,
        latent_max: float = 0.59,
    ) -> None:
        self.llm = llm_client
        self.explicit_min = explicit_min
        self.explicit_max = explicit_max
        self.latent_min = latent_min
        self.latent_max = latent_max

    def _ranges(self, classification: str) -> tuple[float, float, bool]:
        cls = (classification or "").lower()
        if cls.startswith("explicit"):
            return self.explicit_min, self.explicit_max, True
        return self.latent_min, self.latent_max, False

    def __call__(
        self,
        user_input: str,
        retrieval: RetrievalResult,
        effective_surprisal: float,
        belief_store: BeliefStore,
        turn: int,
    ) -> Dict[str, Any]:
        prompt = PROFILE_AGENT_PROMPT.format(
            user_input=user_input,
            retrieved_context=_format_context(retrieval),
            effective_surprisal=float(effective_surprisal),
        )
        response = self.llm.complete(prompt=prompt, system="Return strict JSON.")
        parsed = LLMClient.parse_json(response.text) or {}

        classification = parsed.get("classification") or "latent_inference"
        content = parsed.get("hypothesis_content") or user_input.strip()
        keywords = parsed.get("evidence_keywords") or []

        w_min, w_max, default_protection = self._ranges(classification)
        w0 = w_min + _sigmoid(float(effective_surprisal)) * (w_max - w_min)

        try:
            agent_conf = float(parsed.get("initial_confidence", w0))
        except (TypeError, ValueError):
            agent_conf = w0
        agent_conf = max(w_min, min(w_max, agent_conf))
        # Average to combine the closed-form prior with the agent's bounded score.
        weight = 0.5 * (w0 + agent_conf)

        decay_protection = bool(parsed.get("decay_protection", default_protection))

        hyp = MemoryItem(
            content=content,
            mtype=MemoryType.HYPOTHESIS,
            weight=weight,
            created_turn=turn,
            last_updated_turn=turn,
            decay_protection=decay_protection,
            classification=classification,
            keywords=list(keywords) if isinstance(keywords, list) else [],
            metadata={"profile_agent_decision_logic": parsed.get("decision_logic", "")},
        )
        belief_store.add(hyp)

        return {
            "hypothesis": hyp,
            "classification": classification,
            "initial_weight": weight,
            "raw_response": response.text,
        }
