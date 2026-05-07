"""MAINTAIN operator.

The deterministic update rule is

    w_{t+1}(m) = w_t(m) + η_t(m) (1 - w_t(m)),     m ∈ C_t ∩ B_t,

where ``η_t(m)`` is the per-item ``EVIDENCE_STRENGTH`` returned by the
maintain sub-agent. The agent may also propose a refinement appended to a
parent belief.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..agent.llm import LLMClient
from ..agent.prompts import MAINTAIN_AGENT_PROMPT
from ..memory.items import MemoryItem, MemoryType
from ..memory.store import BeliefStore
from ..retrieval.retriever import RetrievalResult
from ..utils.logging import get_logger


_LOGGER = get_logger("precomem.maintain")


def _format_memory_block(items: List[MemoryItem]) -> str:
    if not items:
        return "(none)"
    lines = []
    for m in items:
        lines.append(
            f"- id={m.item_id} type={m.mtype.value} weight={m.weight:.2f} "
            f"content=\"{m.content}\""
        )
    return "\n".join(lines)


class MaintainOperator:
    def __init__(
        self,
        llm_client: LLMClient,
        eta_min: float = 0.05,
        eta_max: float = 1.0,
    ) -> None:
        self.llm = llm_client
        self.eta_min = float(eta_min)
        self.eta_max = float(eta_max)

    def __call__(
        self,
        user_input: str,
        retrieval: RetrievalResult,
        effective_surprisal: float,
        belief_store: BeliefStore,
        turn: int,
    ) -> Dict[str, Any]:
        if retrieval.n == 0:
            return {"updates": [], "refinements": [], "raw_response": ""}

        prompt = MAINTAIN_AGENT_PROMPT.format(
            existing_memories=_format_memory_block(retrieval.items),
            user_input=user_input,
            effective_surprisal=float(effective_surprisal),
        )
        response = self.llm.complete(prompt=prompt, system="Return strict JSON.")
        parsed = LLMClient.parse_json(response.text) or {}
        reinforced = parsed.get("reinforced_memories") or []
        refinement = parsed.get("refinement_action") or {}

        updates: List[Dict[str, Any]] = []
        for rec in reinforced:
            mid = rec.get("id")
            item = belief_store.get(mid)
            if item is None:
                continue
            try:
                eta = float(rec.get("evidence_strength", 0.0))
            except (TypeError, ValueError):
                eta = 0.0
            eta = max(self.eta_min, min(self.eta_max, eta))
            old_w = item.weight
            item.weight = old_w + eta * (1.0 - old_w)
            item.last_updated_turn = turn
            item.clamp()
            updates.append(
                {
                    "id": mid,
                    "eta": eta,
                    "old_weight": old_w,
                    "new_weight": item.weight,
                    "reason": rec.get("reason", ""),
                }
            )

        refinements: List[Dict[str, Any]] = []
        if refinement and refinement.get("type") not in (None, "none", ""):
            parent_id = refinement.get("target_parent_id")
            new_content = refinement.get("new_content")
            parent = belief_store.get(parent_id) if parent_id else None
            if parent is not None and new_content:
                addition = (
                    f"{parent.content} | refinement[{refinement.get('type')}]: "
                    f"{new_content}"
                )
                parent.content = addition
                parent.last_updated_turn = turn
                refinements.append(
                    {
                        "parent": parent_id,
                        "type": refinement.get("type"),
                        "new_content": new_content,
                    }
                )

        return {
            "updates": updates,
            "refinements": refinements,
            "raw_response": response.text,
        }
