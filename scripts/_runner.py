"""Shared runner used by ``run_locomo.py``, ``run_longmemeval.py`` ...

Per benchmark sample we
1. instantiate a fresh PreCoMem agent;
2. stream the dialogue through ``PreCoMem.step`` so that the belief
   store self-evolves under MAINTAIN/PROFILE/CORRECT;
3. for every QA pair, call ``PreCoMem.query`` (read-only RAG) with the
   benchmark-specific QA prompt; and
4. score predictions with the ensemble LLM judge.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from benchmarks.base import BenchmarkSample, DialogueTurn, QAPair
from evaluation.judge import EnsembleJudge, LLMJudge, build_default_ensemble
from evaluation.prompts import build_qa_prompt
from precomem.agent.llm import build_llm_client
from precomem.agent.precomem import PreCoMem
from precomem.utils.config import load_config
from precomem.utils.logging import get_logger, set_seed


_LOGGER = get_logger("precomem.runner")


@dataclass
class RunnerSettings:
    benchmark: str
    backbone: str
    config_path: Optional[str]
    data_path: str
    out_dir: str
    seeds: Sequence[int]
    limit: Optional[int]
    skip_judge: bool
    judge_primary: str
    judge_aux: List[str]


def parse_common_args(parser: argparse.ArgumentParser) -> argparse.Namespace:
    parser.add_argument("--data", required=True, help="Path to benchmark file")
    parser.add_argument("--config", default=None, help="Optional override YAML")
    parser.add_argument("--backbone", default=None, help="LLM backbone override")
    parser.add_argument("--out-dir", default="results", help="Output directory")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds")
    parser.add_argument("--limit", type=int, default=None, help="Sample limit")
    parser.add_argument("--skip-judge", action="store_true",
                        help="Run inference only, write predictions JSONL")
    parser.add_argument("--judge-primary", default="gpt-4.1-mini",
                        help="Primary judge model")
    parser.add_argument("--judge-aux", default="gemini-2.5-flash,gemini-2.5-flash",
                        help="Comma-separated auxiliary judges")
    return parser.parse_args()


def _build_agent(backbone: Optional[str], config_path: Optional[str]) -> PreCoMem:
    overrides: Dict[str, Any] = {}
    if backbone:
        overrides.setdefault("backbone", {})["model"] = backbone
    cfg = load_config(config_path, overrides=overrides if overrides else None)
    return PreCoMem(config=cfg)


def _stream_dialogue(agent: PreCoMem, dialogue: List[DialogueTurn]) -> None:
    """Replay a recorded dialogue through the full PreCoMem pipeline.

    Each (user, assistant) pair is forwarded to :meth:`PreCoMem.observe`
    so that MAINTAIN / PROFILE / CORRECT actually fire during replay.
    Any trailing user message without a matching assistant turn is
    routed through ``observe`` with an empty response.
    """
    user_buffer = ""
    asst_buffer = ""
    for turn in dialogue:
        if turn.as_user():
            if user_buffer:
                # Two consecutive user turns: flush the previous one.
                agent.observe(user=user_buffer, assistant=asst_buffer or "")
                user_buffer, asst_buffer = "", ""
            user_buffer = turn.text
        else:
            asst_buffer = turn.text
            if user_buffer:
                agent.observe(user=user_buffer, assistant=asst_buffer)
                user_buffer, asst_buffer = "", ""
    if user_buffer:
        agent.observe(user=user_buffer, assistant=asst_buffer or "")


def _run_qa(
    agent: PreCoMem,
    sample: BenchmarkSample,
    benchmark: str,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for qa in sample.qa_pairs:
        context_memories = _format_context_for_qa(agent)
        prompt = build_qa_prompt(
            benchmark=benchmark,
            question=qa.question,
            context_memories=context_memories,
            options=qa.options,
        )
        prediction = agent.llm.complete(prompt=prompt).text.strip()
        answer_only = _extract_answer(prediction)
        out.append(
            {
                "qid": qa.qid,
                "sample_id": sample.sample_id,
                "question": qa.question,
                "category": qa.category,
                "options": qa.options,
                "gold": qa.answer,
                "prediction": prediction,
                "answer": answer_only,
                "evidence": qa.evidence,
                "meta": qa.meta,
            }
        )
    return out


def _format_context_for_qa(agent: PreCoMem) -> str:
    """Format Top-K beliefs + linked episodic excerpts for the QA prompt."""
    cache = agent.state.episodic_cache
    last_traces = list(cache._traces)[-30:] if hasattr(cache, "_traces") else []
    lines: List[str] = []
    for tr in last_traces:
        lines.append(
            f"[turn {tr.turn}] User: {tr.user}\n[turn {tr.turn}] Assistant: {tr.assistant}"
        )
    beliefs = sorted(
        agent.state.belief_store.items(),
        key=lambda m: m.weight,
        reverse=True,
    )[:32]
    if beliefs:
        lines.append("\nConsolidated beliefs (most-confident first):")
        for m in beliefs:
            lines.append(
                f"- type={m.mtype.value} weight={m.weight:.2f} content=\"{m.content}\""
            )
    return "\n".join(lines) if lines else "(no memory available)"


def _extract_answer(text: str) -> str:
    if not text:
        return ""
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.lower().startswith("answer:"):
            return line.split(":", 1)[1].strip()
    return text.strip()


def _build_judge(
    skip: bool, primary: str, aux: List[str]
) -> Optional[EnsembleJudge]:
    if skip:
        return None
    aux = [a for a in aux if a]
    return build_default_ensemble(primary_model=primary, aux_models=tuple(aux))


def run(
    benchmark: str,
    samples: List[BenchmarkSample],
    settings: RunnerSettings,
) -> Dict[str, Any]:
    out_dir = Path(settings.out_dir) / f"{benchmark}_{int(time.time())}"
    out_dir.mkdir(parents=True, exist_ok=True)
    judge = _build_judge(
        settings.skip_judge, settings.judge_primary, settings.judge_aux
    )

    aggregate: Dict[str, Any] = {
        "benchmark": benchmark,
        "backbone": settings.backbone,
        "n_samples": len(samples),
        "seeds": list(settings.seeds),
        "metrics_by_seed": {},
    }

    if settings.limit is not None:
        samples = samples[: settings.limit]

    for seed in settings.seeds:
        set_seed(seed)
        seed_dir = out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        records: List[Dict[str, Any]] = []
        for sample in samples:
            agent = _build_agent(settings.backbone, settings.config_path)
            _stream_dialogue(agent, sample.dialogue)
            qa_records = _run_qa(agent, sample, benchmark)
            for rec in qa_records:
                rec["seed"] = seed
                records.append(rec)
                _LOGGER.info(
                    "[%s/seed=%d] %s -> %s",
                    sample.sample_id,
                    seed,
                    rec["qid"],
                    rec["answer"][:80],
                )
            agent.dump_history(str(seed_dir / f"{sample.sample_id}.history.jsonl"))

        # Score
        scored = _judge_records(records, benchmark, judge) if judge else records

        with (seed_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for r in scored:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        aggregate["metrics_by_seed"][str(seed)] = _summarise(scored)

    aggregate["metrics"] = _aggregate_seeds(aggregate["metrics_by_seed"])
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(aggregate, f, ensure_ascii=False, indent=2)
    _LOGGER.info("Run complete: %s", out_dir)
    return aggregate


def _judge_records(
    records: List[Dict[str, Any]],
    benchmark: str,
    judge: EnsembleJudge,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in records:
        verdict = judge.judge(
            benchmark=benchmark,
            question=rec["question"],
            gold=rec["gold"],
            prediction=rec["answer"] or rec["prediction"],
            question_type=rec.get("category"),
            options=rec.get("options"),
        )
        rec = dict(rec)
        rec["judge"] = verdict
        rec["score"] = verdict["score"]
        out.append(rec)
    return out


def _summarise(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"n": 0, "overall": 0.0}
    by_cat: Dict[str, List[float]] = {}
    overall: List[float] = []
    for r in records:
        score = float(r.get("score", 0.0))
        overall.append(score)
        cat = r.get("category") or "overall"
        by_cat.setdefault(cat, []).append(score)
    return {
        "n": len(records),
        "overall": round(100.0 * sum(overall) / max(len(overall), 1), 4),
        "per_category": {
            k: round(100.0 * sum(v) / max(len(v), 1), 4) for k, v in by_cat.items()
        },
    }


def _aggregate_seeds(by_seed: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    if not by_seed:
        return {}
    overalls = [m["overall"] for m in by_seed.values() if "overall" in m]
    cat_keys: set = set()
    for m in by_seed.values():
        cat_keys.update((m.get("per_category") or {}).keys())
    per_cat = {}
    for k in cat_keys:
        vals = [
            m.get("per_category", {}).get(k)
            for m in by_seed.values()
            if m.get("per_category", {}).get(k) is not None
        ]
        if vals:
            per_cat[k] = {
                "mean": round(sum(vals) / len(vals), 4),
                "std": round(_std(vals), 4),
            }
    return {
        "overall_mean": round(sum(overalls) / len(overalls), 4) if overalls else 0.0,
        "overall_std": round(_std(overalls), 4),
        "per_category": per_cat,
    }


def _std(values: List[float]) -> float:
    if len(values) <= 1:
        return 0.0
    m = sum(values) / len(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5
