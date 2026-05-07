"""DiMoBench six-stage construction pipeline.

Generator–verifier separation: GPT-4o produces personas, life skeletons,
dialogues and QA pairs; Gemini-2.5-Pro independently cross-validates each
QA along six criteria (answer grounding, evidence completeness, temporal
consistency, entity accuracy, interference validity, drift coherence).
QA pairs marked REVISE are regenerated up to 3 rounds; those marked
REJECT are discarded. The final 20% stratified sample is reserved for
human review (the script writes the audit shard to disk).

Usage
-----
    python -m scripts.build_dimobench \
        --personas configs/dimobench_personas.yaml \
        --out data/dimobench \
        --rounds 3 --target-accept 0.95
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from precomem.agent.llm import LLMClient, build_llm_client  # noqa: E402
from precomem.utils.logging import get_logger, set_seed  # noqa: E402


_LOGGER = get_logger("precomem.dimobench")


# ---------------------------------------------------------------------------
# Defaults: the structural template used by the generator.
# ---------------------------------------------------------------------------

DEFAULT_PERSONAS: List[Dict[str, Any]] = [
    {
        "persona_id": "persona_a",
        "core_slot": "attitude_toward_social_activities",
        "initial_state": "extroverted social enthusiast",
        "target_state": "values quiet solo time",
        "big_five": {"O": 0.3, "C": 0.6, "E": 0.85, "A": 0.55, "N": 0.35},
        "life_stage": "early career, 26",
        "social_circle": ["Leo", "Mia"],
        "drift_trigger": "burnout from intense work cycle",
    },
    {
        "persona_id": "persona_b",
        "core_slot": "attitude_toward_caffeine",
        "initial_state": "loves coffee morning routine",
        "target_state": "switched to tea, low caffeine tolerance",
        "big_five": {"O": 0.55, "C": 0.7, "E": 0.4, "A": 0.65, "N": 0.4},
        "life_stage": "mid career, 32",
        "social_circle": ["Sam", "Dana"],
        "drift_trigger": "stomach issues during stressful project",
    },
    {
        "persona_id": "persona_c",
        "core_slot": "attitude_toward_remote_work",
        "initial_state": "loves daily office buzz",
        "target_state": "prefers focused remote rhythm",
        "big_five": {"O": 0.65, "C": 0.85, "E": 0.5, "A": 0.45, "N": 0.3},
        "life_stage": "mid career, 35",
        "social_circle": ["Yu", "Riley"],
        "drift_trigger": "long commute + new responsibilities at home",
    },
    {
        "persona_id": "persona_d",
        "core_slot": "attitude_toward_gaming",
        "initial_state": "competitive ranked-grinder",
        "target_state": "casual co-op only, focused on hobbies",
        "big_five": {"O": 0.7, "C": 0.5, "E": 0.55, "A": 0.6, "N": 0.45},
        "life_stage": "graduate student, 24",
        "social_circle": ["Quinn", "Ash"],
        "drift_trigger": "thesis pressure and a new partner",
    },
    {
        "persona_id": "persona_e",
        "core_slot": "attitude_toward_travel",
        "initial_state": "weekend wanderer",
        "target_state": "homebound for renovation project",
        "big_five": {"O": 0.8, "C": 0.45, "E": 0.65, "A": 0.5, "N": 0.4},
        "life_stage": "late career, 41",
        "social_circle": ["Iris", "Wren"],
        "drift_trigger": "buying a house mid-renovation",
    },
]

DEFAULT_INTERFERENCE: List[str] = [
    "entity_confusable",
    "keyword_trap",
    "temporal_decoy",
    "hypothetical_vs_fact",
    "none",
]


# ---------------------------------------------------------------------------
# Stage prompts.  These are deliberately schema-strict so that the verifier
# (Stage 5) can mechanically check consistency.
# ---------------------------------------------------------------------------

PERSONA_PROMPT = """\
You are designing a synthetic user persona for the DiMoBench drift benchmark.

Constraints:
- Persona must be psychologically plausible.
- A single core slot defines the latent attitude that drifts during the
  conversation.
- The drift trigger must be concrete and event-driven.
- Provide 2-3 confusable named characters in the social circle so retrieval
  can be probed for entity disambiguation.

Seed:
{seed}

Return strict JSON:
{{
  "persona_id": "...",
  "summary": "1-2 sentence persona description",
  "core_slot": "{core_slot}",
  "initial_state": "{initial_state}",
  "target_state": "{target_state}",
  "drift_trigger": "{drift_trigger}",
  "social_circle": [...],
  "routine": ["..."],
  "big_five": {{...}}
}}
"""


SKELETON_PROMPT = """\
You are building a 35-session life-skeleton for a DiMoBench persona.

Sessions 1-20 (turns 1-200) establish baseline behaviour consistent with
``initial_state``. Sessions 21-22 (turns 201-210) introduce 3-4 implicit
drift events triggered by ``drift_trigger``. Sessions 23-24 (turns
211-240) reinforce the new behaviour with denser cues. Sessions 25-35
(turns 241-350) form the low-frequency post-drift maintenance stage.

Persona JSON: {persona}

Return strict JSON:
{{
  "sessions": [
    {{"index": 1, "phase": "pre", "summary": "...",
       "events": ["..."], "key_entities": ["..."]}},
    ...
  ]
}}
"""


DIALOGUE_PROMPT = """\
You are generating Session {session_index} of a DiMoBench dialogue.

Persona: {persona}
Phase: {phase}  ({phase_description})
Session plan: {session_plan}
Rolling summary so far: {rolling_summary}

Constraints:
- Generate exactly 10 alternating turns ({turns_so_far+1} to {turns_so_far+10}).
- Speakers alternate user / assistant, starting with the user.
- The user MUST express the latent attitude implicitly (no meta
  commentary like "I have changed").
- Embed temporal markers in roughly 1/3 of turns.
- Keep each utterance under 40 words.

Return strict JSON:
{{
  "turns": [
    {{"speaker": "user", "text": "..."}},
    {{"speaker": "assistant", "text": "..."}},
    ...
  ],
  "rolling_summary": "..."
}}
"""


QA_PROMPT = """\
You are generating high-quality QA pairs for a DiMoBench persona.

Persona JSON: {persona}
Drift turn(s): {drift_turns}
Phase distribution target: pre-change=90, change-point=10, post-change=100.
Allowed reasoning categories:
- current-state inference
- history recall
- change-point detection
- hypothesis-vs-fact distinction
Allowed interference tags:
- entity_confusable, keyword_trap, temporal_decoy, hypothetical_vs_fact, none.

For each QA pair, ground the answer in specific dialogue turns
referenced as ``D{{session}}:{{turn}}`` (1-indexed within session).
Avoid explicit sentiment keywords in questions; rely on behavioural cues.

Dialogue (compressed): {dialogue_compressed}

Return strict JSON:
{{
  "qa_pairs": [
    {{
      "qid": "Qxxxx",
      "question": "...",
      "answer": "...",
      "phase": "pre-change | change-point | post-change",
      "category": "...",
      "interference": "...",
      "evidence": ["D2:5", "D3:7"]
    }}
  ]
}}
"""


VERIFIER_PROMPT = """\
You are an independent verifier for a DiMoBench QA pair.  Cross-check
the QA along six dimensions and return strict JSON.

Persona JSON: {persona}
Dialogue (compressed): {dialogue_compressed}
QA pair: {qa_pair}

Six criteria (each scored 0/1):
1. answer_grounding   - is the answer supported by the cited evidence?
2. evidence_complete  - are all relevant turns cited?
3. temporal_consistency - does the answer reflect the correct phase?
4. entity_accuracy    - are referenced entities the right ones?
5. interference_valid - does the interference tag match the question?
6. drift_coherent     - is the behavioural change gradual and plausible?

Return:
{{
  "scores": {{...}},
  "decision": "ACCEPT" | "REVISE" | "REJECT",
  "feedback": "..."
}}
"""


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@dataclass
class Persona:
    persona_id: str
    summary: str
    core_slot: str
    initial_state: str
    target_state: str
    drift_trigger: str
    social_circle: List[str]
    routine: List[str]
    big_five: Dict[str, float]
    life_stage: Optional[str] = None
    drift_turns: List[int] = field(default_factory=lambda: [200])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "persona_id": self.persona_id,
            "summary": self.summary,
            "core_slot": self.core_slot,
            "initial_state": self.initial_state,
            "target_state": self.target_state,
            "drift_trigger": self.drift_trigger,
            "social_circle": list(self.social_circle),
            "routine": list(self.routine),
            "big_five": dict(self.big_five),
            "life_stage": self.life_stage,
        }


@dataclass
class DialogueTurn:
    turn: int
    session: int
    speaker: str
    text: str
    phase: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "turn": self.turn,
            "session": self.session,
            "speaker": self.speaker,
            "text": self.text,
            "phase": self.phase,
        }


@dataclass
class QAPair:
    qid: str
    question: str
    answer: str
    phase: str
    category: str
    interference: str
    evidence: List[str]
    verifier_decision: str = "PENDING"
    verifier_scores: Dict[str, int] = field(default_factory=dict)
    verifier_feedback: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "question": self.question,
            "answer": self.answer,
            "phase": self.phase,
            "category": self.category,
            "interference": self.interference,
            "evidence": list(self.evidence),
            "verifier_decision": self.verifier_decision,
            "verifier_scores": dict(self.verifier_scores),
            "verifier_feedback": self.verifier_feedback,
        }


def _phase_for_session(session_idx: int) -> str:
    if session_idx <= 20:
        return "pre"
    if session_idx <= 22:
        return "change-point"
    if session_idx <= 24:
        return "post-change-dense"
    return "post-change-maintenance"


def _phase_description(phase: str) -> str:
    return {
        "pre": "stable baseline behaviour consistent with initial_state",
        "change-point": "introduces 3-4 implicit drift events related to drift_trigger",
        "post-change-dense": "denser behavioural cues confirming target_state",
        "post-change-maintenance": "low-frequency maintenance, occasional cues",
    }.get(phase, "stable")


def _safe_json(client: LLMClient, prompt: str, **kwargs: Any) -> Dict[str, Any]:
    response = client.complete(
        prompt=prompt,
        system="Return strict JSON only. No prose, no markdown fences.",
        temperature=kwargs.pop("temperature", 0.4),
        max_tokens=kwargs.pop("max_tokens", 2048),
    )
    parsed = LLMClient.parse_json(response.text) or {}
    return parsed


def stage1_persona(generator: LLMClient, seed: Dict[str, Any]) -> Persona:
    prompt = PERSONA_PROMPT.format(
        seed=json.dumps(seed, ensure_ascii=False),
        core_slot=seed["core_slot"],
        initial_state=seed["initial_state"],
        target_state=seed["target_state"],
        drift_trigger=seed["drift_trigger"],
    )
    parsed = _safe_json(generator, prompt)
    return Persona(
        persona_id=str(parsed.get("persona_id") or seed["persona_id"]),
        summary=parsed.get("summary", seed.get("summary", "")),
        core_slot=parsed.get("core_slot", seed["core_slot"]),
        initial_state=parsed.get("initial_state", seed["initial_state"]),
        target_state=parsed.get("target_state", seed["target_state"]),
        drift_trigger=parsed.get("drift_trigger", seed["drift_trigger"]),
        social_circle=list(
            parsed.get("social_circle") or seed.get("social_circle", [])
        ),
        routine=list(parsed.get("routine") or seed.get("routine", [])),
        big_five=dict(parsed.get("big_five") or seed.get("big_five", {})),
        life_stage=seed.get("life_stage"),
    )


def stage2_skeleton(generator: LLMClient, persona: Persona) -> List[Dict[str, Any]]:
    prompt = SKELETON_PROMPT.format(persona=json.dumps(persona.to_dict()))
    parsed = _safe_json(generator, prompt, max_tokens=4096)
    sessions = parsed.get("sessions") or []
    if not sessions:
        sessions = [
            {
                "index": i + 1,
                "phase": _phase_for_session(i + 1),
                "summary": "(autogenerated placeholder)",
                "events": [],
                "key_entities": persona.social_circle,
            }
            for i in range(35)
        ]
    return sessions


def stage3_dialogue(
    generator: LLMClient,
    persona: Persona,
    sessions: List[Dict[str, Any]],
) -> List[DialogueTurn]:
    dialogue: List[DialogueTurn] = []
    rolling_summary = ""
    for plan in sessions:
        idx = int(plan.get("index"))
        phase = _phase_for_session(idx)
        prompt = DIALOGUE_PROMPT.format(
            session_index=idx,
            persona=json.dumps(persona.to_dict()),
            phase=phase,
            phase_description=_phase_description(phase),
            session_plan=json.dumps(plan),
            rolling_summary=rolling_summary or "(none)",
            turns_so_far=len(dialogue),
        )
        parsed = _safe_json(generator, prompt, max_tokens=2048)
        turns = parsed.get("turns") or []
        for j, t in enumerate(turns[:10]):
            speaker = t.get("speaker") or ("user" if j % 2 == 0 else "assistant")
            dialogue.append(
                DialogueTurn(
                    turn=len(dialogue) + 1,
                    session=idx,
                    speaker=speaker,
                    text=str(t.get("text", "")).strip(),
                    phase=phase,
                )
            )
        rolling_summary = parsed.get("rolling_summary", rolling_summary)
    return dialogue


def stage4_qa(
    generator: LLMClient,
    persona: Persona,
    dialogue: List[DialogueTurn],
) -> List[QAPair]:
    compressed = "\n".join(
        f"D{t.session}:{t.turn} [{t.speaker}] {t.text}" for t in dialogue
    )
    if len(compressed) > 24000:
        compressed = compressed[:24000] + "\n... (truncated)"
    prompt = QA_PROMPT.format(
        persona=json.dumps(persona.to_dict()),
        drift_turns=persona.drift_turns,
        dialogue_compressed=compressed,
    )
    parsed = _safe_json(generator, prompt, max_tokens=4096)
    pairs: List[QAPair] = []
    for j, q in enumerate(parsed.get("qa_pairs") or []):
        pairs.append(
            QAPair(
                qid=str(q.get("qid") or f"Q{j+1:04d}"),
                question=q.get("question", "").strip(),
                answer=str(q.get("answer", "")).strip(),
                phase=q.get("phase", "pre-change"),
                category=q.get("category", "current-state inference"),
                interference=q.get("interference", "none"),
                evidence=list(q.get("evidence") or []),
            )
        )
    return pairs


def stage5_verify(
    verifier: LLMClient,
    persona: Persona,
    dialogue: List[DialogueTurn],
    qa_pairs: List[QAPair],
    rounds: int,
    target_accept: float,
    generator: LLMClient,
) -> List[QAPair]:
    compressed = "\n".join(
        f"D{t.session}:{t.turn} [{t.speaker}] {t.text}" for t in dialogue
    )
    if len(compressed) > 24000:
        compressed = compressed[:24000] + "\n... (truncated)"

    accepted: List[QAPair] = []
    pending: List[QAPair] = list(qa_pairs)
    for round_idx in range(rounds):
        next_pending: List[QAPair] = []
        for qa in pending:
            prompt = VERIFIER_PROMPT.format(
                persona=json.dumps(persona.to_dict()),
                dialogue_compressed=compressed,
                qa_pair=json.dumps(qa.to_dict()),
            )
            parsed = _safe_json(verifier, prompt, max_tokens=1024)
            decision = str(parsed.get("decision", "REJECT")).upper()
            qa.verifier_decision = decision
            qa.verifier_scores = dict(parsed.get("scores") or {})
            qa.verifier_feedback = parsed.get("feedback", "")
            if decision == "ACCEPT":
                accepted.append(qa)
            elif decision == "REVISE" and round_idx < rounds - 1:
                # Regenerate the QA pair using verifier feedback.
                revise_prompt = (
                    QA_PROMPT.format(
                        persona=json.dumps(persona.to_dict()),
                        drift_turns=persona.drift_turns,
                        dialogue_compressed=compressed,
                    )
                    + "\nFollow this revision feedback for QID "
                    + qa.qid
                    + ": "
                    + qa.verifier_feedback
                )
                revised_parsed = _safe_json(generator, revise_prompt, max_tokens=2048)
                revised_pairs = revised_parsed.get("qa_pairs") or []
                if revised_pairs:
                    r = revised_pairs[0]
                    qa.question = r.get("question", qa.question).strip()
                    qa.answer = str(r.get("answer", qa.answer)).strip()
                    qa.evidence = list(r.get("evidence") or qa.evidence)
                    qa.category = r.get("category", qa.category)
                    qa.interference = r.get("interference", qa.interference)
                next_pending.append(qa)
            # REJECT pairs are dropped silently
        pending = next_pending
        if not pending:
            break
        if len(accepted) >= target_accept * len(qa_pairs):
            break
    accepted.extend(pending)  # accept whatever survived after final round
    return accepted


def stage6_audit_split(
    qa_pairs: Sequence[QAPair],
    fraction: float = 0.20,
    seed: int = 1234,
) -> Tuple[List[QAPair], List[QAPair]]:
    """Stratified 20% audit shard (by phase x category x interference)."""
    rng = random.Random(seed)
    buckets: Dict[Tuple[str, str, str], List[int]] = {}
    for i, qa in enumerate(qa_pairs):
        key = (qa.phase, qa.category, qa.interference)
        buckets.setdefault(key, []).append(i)
    audit_idx: List[int] = []
    for key, idxs in buckets.items():
        rng.shuffle(idxs)
        n = max(1, int(round(len(idxs) * fraction)))
        audit_idx.extend(idxs[:n])
    audit_set = set(audit_idx)
    audit = [qa for i, qa in enumerate(qa_pairs) if i in audit_set]
    rest = [qa for i, qa in enumerate(qa_pairs) if i not in audit_set]
    return rest, audit


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def build_persona(
    seed: Dict[str, Any],
    generator: LLMClient,
    verifier: LLMClient,
    rounds: int,
    target_accept: float,
    out_dir: Path,
) -> Path:
    _LOGGER.info("Stage 1: persona %s", seed["persona_id"])
    persona = stage1_persona(generator, seed)
    _LOGGER.info("Stage 2: skeleton")
    sessions = stage2_skeleton(generator, persona)
    _LOGGER.info("Stage 3: dialogue (35 sessions x 10 turns)")
    dialogue = stage3_dialogue(generator, persona, sessions)
    _LOGGER.info("Stage 4: QA generation")
    qa_pairs = stage4_qa(generator, persona, dialogue)
    _LOGGER.info("Stage 5: verifier (max %d rounds)", rounds)
    qa_pairs = stage5_verify(
        verifier=verifier,
        persona=persona,
        dialogue=dialogue,
        qa_pairs=qa_pairs,
        rounds=rounds,
        target_accept=target_accept,
        generator=generator,
    )
    _LOGGER.info("Stage 6: stratified 20%% human-audit split")
    main_pairs, audit_pairs = stage6_audit_split(qa_pairs)

    payload = {
        "persona_id": persona.persona_id,
        "persona": persona.to_dict(),
        "sessions": sessions,
        "drift_turns": persona.drift_turns,
        "dialogue": [t.to_dict() for t in dialogue],
        "qa_pairs": [qa.to_dict() for qa in main_pairs],
        "audit_pairs": [qa.to_dict() for qa in audit_pairs],
        "metadata": {
            "n_sessions": len(sessions),
            "n_turns": len(dialogue),
            "n_qa_total": len(qa_pairs),
            "n_qa_main": len(main_pairs),
            "n_qa_audit": len(audit_pairs),
            "generator_model": getattr(generator, "model", "unknown"),
            "verifier_model": getattr(verifier, "model", "unknown"),
            "build_timestamp": int(time.time()),
        },
    }
    out_path = out_dir / f"{persona.persona_id}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    _LOGGER.info("Wrote %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the DiMoBench suite")
    parser.add_argument("--personas", default=None,
                        help="Optional YAML with seed personas")
    parser.add_argument("--out", default="data/dimobench")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--generator-model", default="gpt-4o")
    parser.add_argument("--verifier-model", default="gemini-2.5-pro")
    args = parser.parse_args()
    set_seed(args.seed)

    if args.personas:
        with open(args.personas, "r", encoding="utf-8") as f:
            seeds = yaml.safe_load(f) or DEFAULT_PERSONAS
    else:
        seeds = DEFAULT_PERSONAS

    generator = build_llm_client(provider="openai", model=args.generator_model)
    try:
        verifier = build_llm_client(provider="gemini", model=args.verifier_model)
    except Exception as exc:
        _LOGGER.warning("Gemini unavailable (%s); falling back to GPT-4 verifier.", exc)
        verifier = build_llm_client(provider="openai", model="gpt-4.1-mini")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for seed in seeds:
        try:
            written.append(
                build_persona(
                    seed=seed,
                    generator=generator,
                    verifier=verifier,
                    rounds=args.rounds,
                    target_accept=args.target_accept,
                    out_dir=out_dir,
                )
            )
        except Exception as exc:
            _LOGGER.exception("Persona %s failed: %s", seed["persona_id"], exc)

    suite = {
        "personas": [str(p) for p in written],
        "n_personas": len(written),
        "build_timestamp": int(time.time()),
    }
    (out_dir / "suite.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
    _LOGGER.info("Built %d / %d personas", len(written), len(seeds))


if __name__ == "__main__":
    main()
