"""CORRECT operator (Eq. 10).

For every retrieved belief ``m`` the Correct-Agent returns a
per-item severity ``ζ_t(m) ∈ [0, 1]`` and we apply

    w_{t+1}(m) = w_t(m) · exp(-β · x_t · ζ_t(m)),    m ∈ C_t ∩ B_t.

If the agent flags ``operation = archive_and_replace`` we additionally
mark the old item as deprecated and instantiate a fresh FACT belief
carrying ``new_fact_content``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from ..agent.llm import LLMClient
from ..agent.prompts import CORRECT_AGENT_PROMPT
from ..memory.items import MemoryItem, MemoryType
from ..memory.store import BeliefStore
from ..retrieval.retriever import RetrievalResult


def _format_memory_block(retrieval: RetrievalResult) -> str:
    if retrieval.n == 0:
        return "(none)"
    lines = []
    for m in retrieval.items:
        lines.append(
            f"- id={m.item_id} type={m.mtype.value} weight={m.weight:.2f} "
            f"content=\"{m.content}\""
        )
    return "\n".join(lines)


class CorrectOperator:
    def __init__(self, llm_client: LLMClient, beta: float = 1.0) -> None:
        self.llm = llm_client
        self.beta = float(beta)

    def __call__(
        self,
        user_input: str,
        retrieval: RetrievalResult,
        effective_surprisal: float,
        belief_store: BeliefStore,
        turn: int,
    ) -> Dict[str, Any]:
        if retrieval.n == 0:
            return {"updates": [], "new_fact": None, "raw_response": ""}

        prompt = CORRECT_AGENT_PROMPT.format(
            user_input=user_input,
            retrieved_context=_format_memory_block(retrieval),
            effective_surprisal=float(effective_surprisal),
        )
        response = self.llm.complete(prompt=prompt, system="Return strict JSON.")
        parsed = LLMClient.parse_json(response.text) or {}
        contradicted: List[Dict[str, Any]] = parsed.get("contradicted_memories") or []

        x_t = float(effective_surprisal)
        updates: List[Dict[str, Any]] = []
        for rec in contradicted:
            mid = rec.get("id")
            item = belief_store.get(mid)
            if item is None:
                continue
            try:
                severity = float(rec.get("severity", 0.0))
            except (TypeError, ValueError):
                severity = 0.0
            severity = max(0.0, min(1.0, severity))
            old_w = item.weight
            decayed = old_w * math.exp(-self.beta * x_t * severity)
            item.weight = decayed
            item.last_updated_turn = turn
            if rec.get("operation") == "archive_and_replace":
                item.deprecated = True
            item.clamp()
            updates.append(
                {
                    "id": mid,
                    "severity": severity,
                    "operation": rec.get("operation", "decrease_confidence"),
                    "old_weight": old_w,
                    "new_weight": item.weight,
                    "reason": rec.get("reason", ""),
                }
            )

        new_fact: Optional[MemoryItem] = None
        new_content = parsed.get("new_fact_content")
        conflict_type = parsed.get("conflict_type", "correction")
        if new_content and isinstance(new_content, str) and new_content.strip():
            new_fact = MemoryItem(
                content=new_content.strip(),
                mtype=MemoryType.FACT,
                weight=0.85,  # paper places stable FACTs at w >= 0.80
                created_turn=turn,
                last_updated_turn=turn,
                metadata={
                    "origin": "correct_agent",
                    "conflict_type": conflict_type,
                },
            )
            belief_store.add(new_fact)

        return {
            "updates": updates,
            "new_fact": new_fact,
            "diagnosis": parsed.get("diagnosis", ""),
            "raw_response": response.text,
        }
