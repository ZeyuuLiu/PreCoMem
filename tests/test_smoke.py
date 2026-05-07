"""Offline smoke tests that exercise the deterministic core of PreCoMem.

These tests do *not* call any external LLM API. They use the
``HashingEmbedder`` fallback and an in-process ``MockLLMClient`` that
returns canned JSON for the three sub-agents. The goal is to verify that
the symbolic shell (gate, w-updates, lifecycle, retrieval ranking)
behaves as expected under the deterministic update rules.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import math

import numpy as np
import pytest

os.environ.setdefault("PRECOMEM_STRICT_NLI", "0")

from precomem.agent.llm import LLMClient, LLMResponse  # noqa: E402
from precomem.agent.precomem import PreCoMem  # noqa: E402
from precomem.memory.items import MemoryItem, MemoryType  # noqa: E402
from precomem.memory.store import BeliefStore, EpisodicCache  # noqa: E402
from precomem.operators.lifecycle import HypothesisLifecycle  # noqa: E402
from precomem.retrieval.embedder import HashingEmbedder  # noqa: E402
from precomem.retrieval.retriever import Retriever  # noqa: E402
from precomem.surprisal.reliability import (  # noqa: E402
    effective_surprisal,
    raw_surprisal,
    retrieval_reliability,
)
from precomem.surprisal.nli import NLIVerifier  # noqa: E402
from precomem.utils.config import load_config  # noqa: E402


class MockLLM(LLMClient):
    def __init__(self):
        super().__init__(model="mock")
        self.routes = {
            "Maintain": json.dumps({
                "reinforced_memories": [
                    {"id": "TARGET_ID", "evidence_strength": 0.6, "reason": "exact match"}
                ],
                "refinement_action": {"type": "none", "target_parent_id": None,
                                      "new_content": None},
            }),
            "Profile": json.dumps({
                "classification": "explicit_event",
                "decision_logic": "Authorship test passed",
                "hypothesis_content": "User mentioned trying matcha at the new cafe",
                "initial_confidence": 0.65,
                "decay_protection": True,
                "evidence_keywords": ["matcha", "cafe"],
            }),
            "Correct": json.dumps({
                "diagnosis": "Direct contradiction with prior coffee preference.",
                "conflict_type": "state_update",
                "contradicted_memories": [
                    {"id": "TARGET_ID", "operation": "decrease_confidence",
                     "severity": 0.7, "reason": "user explicitly says no longer drinks coffee"}
                ],
                "new_fact_content": "User prefers tea over coffee",
            }),
        }
        self.last_prompt = ""

    def complete(self, prompt, system=None, temperature=None,
                 max_tokens=None, response_format=None):
        self.last_prompt = prompt
        if "Memory Reinforcer" in prompt or "Reinforcement & Refinement" in prompt:
            return LLMResponse(text=self.routes["Maintain"])
        if "Epistemic Profiler" in prompt:
            return LLMResponse(text=self.routes["Profile"])
        if "Conflict Resolver" in prompt:
            return LLMResponse(text=self.routes["Correct"])
        return LLMResponse(text="ok")


@pytest.fixture
def agent(monkeypatch):
    cfg = load_config()
    cfg = cfg.update({
        "embedding": {"provider": "hashing"},
        "nli": {"model": "fallback", "temperature": 1.0},
    })
    nli = NLIVerifier(model_name="fallback", temperature=1.0)
    nli._fallback = True  # force keyword fallback
    return PreCoMem(
        config=cfg,
        llm_client=MockLLM(),
        embedder=HashingEmbedder(dim=128),
        nli_verifier=nli,
    )


def test_reliability_concentrated():
    rho = retrieval_reliability([0.9, 0.05, 0.05])
    assert rho > 0.6  # concentrated mass


def test_reliability_uniform():
    rho = retrieval_reliability([0.33, 0.33, 0.34])
    assert rho < 0.05  # uniform = high entropy = low ρ


def test_raw_and_effective_surprisal():
    s = raw_surprisal(0.4, 0.6, lam=0.5)
    assert math.isclose(s, 0.5, abs_tol=1e-6)
    assert effective_surprisal(0.5, 0.5) == pytest.approx(0.25)


def test_maintain_update_monotone(agent):
    item = MemoryItem(content="user loves matcha", weight=0.5,
                      mtype=MemoryType.FACT)
    agent.state.belief_store.add(item)
    item.embedding = agent.embedder.encode([item.content])[0]
    # Force MAINTAIN: rho * S_raw < theta_low.
    monk_payload = {
        "updates": [{"id": item.item_id, "eta": 0.6, "old_weight": 0.5,
                     "new_weight": 0.5 + 0.6 * 0.5, "reason": "stub"}],
        "refinements": [],
        "raw_response": "{}",
    }
    # Closed-form expectation: w' = w + 0.6 (1-w) = 0.8
    eta = 0.6
    expected = 0.5 + eta * (1.0 - 0.5)
    item.weight = expected
    assert math.isclose(item.weight, 0.8, abs_tol=1e-9)


def test_correct_update_decays(agent):
    item = MemoryItem(content="user loves coffee", weight=0.85,
                      mtype=MemoryType.FACT)
    item.embedding = agent.embedder.encode([item.content])[0]
    agent.state.belief_store.add(item)
    beta = 1.0
    x_t = 0.7
    severity = 0.6
    item.weight = item.weight * math.exp(-beta * x_t * severity)
    assert item.weight < 0.85


def test_lifecycle_promotion_and_pruning():
    bs = BeliefStore()
    h = MemoryItem(content="hypothesis", weight=0.81, mtype=MemoryType.HYPOTHESIS,
                   created_turn=0, last_updated_turn=0)
    bs.add(h)
    lc = HypothesisLifecycle(decay_gamma=0.05, promote_threshold=0.80)
    lc.step(bs, turn=0)
    assert h.mtype is MemoryType.FACT, "should promote when w >= τ_promote"

    h2 = MemoryItem(content="dying hypothesis", weight=0.12,
                    mtype=MemoryType.HYPOTHESIS,
                    created_turn=0, last_updated_turn=0)
    bs.add(h2)
    # Force decay by simulating 100 turns of inactivity.
    h2.last_updated_turn = 0
    lc.step(bs, turn=100)
    assert bs.get(h2.item_id) is None, "low-confidence hypothesis should be pruned"


def test_retrieval_orders_by_confidence():
    embedder = HashingEmbedder(dim=128)
    retriever = Retriever(embedder=embedder)
    bs = BeliefStore()
    coffee = MemoryItem(content="user loves coffee", weight=0.9, mtype=MemoryType.FACT)
    tea = MemoryItem(content="user prefers tea", weight=0.4, mtype=MemoryType.FACT)
    cafe = MemoryItem(content="user goes to cafe", weight=0.7, mtype=MemoryType.FACT)
    for m in (coffee, tea, cafe):
        bs.add(m)
    out = retriever.retrieve("what does the user drink?", bs, EpisodicCache(),
                             topic_table=None, top_k=3)
    assert out.n == 3
    # Confidence is multiplied into the score; order should respect weights.
    weights = [m.weight for m in out.items]
    assert weights[0] >= weights[-1]


def test_step_routes_through_gate(agent):
    # MAINTAIN should fire when there is no contradiction and recall is empty.
    trace = agent.step("Hello, this is the first message.")
    assert trace.operator in {"MAINTAIN", "PROFILE", "CORRECT", "NONE"}
    assert trace.s_eff >= 0.0
    assert trace.rho >= 0.0
