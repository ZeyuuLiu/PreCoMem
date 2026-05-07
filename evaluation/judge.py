"""LLM-as-judge with a three-judge ensemble."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from precomem.agent.llm import LLMClient, build_llm_client

from .prompts import JUDGE_PROMPTS


@dataclass
class JudgeResult:
    label: str
    raw: str
    benchmark: str
    judge: str
    correct: bool
    extra: Dict[str, Any] = field(default_factory=dict)


class LLMJudge:
    def __init__(self, llm_client: LLMClient, name: Optional[str] = None) -> None:
        self.llm = llm_client
        self.name = name or llm_client.model

    def judge(
        self,
        benchmark: str,
        question: str,
        gold: str,
        prediction: str,
        question_type: Optional[str] = None,
        options: Optional[Sequence[str]] = None,
    ) -> JudgeResult:
        benchmark = benchmark.lower()
        if benchmark not in JUDGE_PROMPTS:
            raise ValueError(f"Unknown benchmark: {benchmark}")
        prompt = self._format_prompt(
            benchmark, question, gold, prediction, question_type, options
        )
        response = self.llm.complete(prompt=prompt, system="Return strict JSON.")
        parsed = LLMClient.parse_json(response.text) or {}
        label = str(parsed.get("label", "")).upper().strip()
        if label not in {"CORRECT", "WRONG"}:
            label = "CORRECT" if "CORRECT" in response.text.upper() else "WRONG"
        return JudgeResult(
            label=label,
            raw=response.text,
            benchmark=benchmark,
            judge=self.name,
            correct=label == "CORRECT",
        )

    @staticmethod
    def _format_prompt(
        benchmark: str,
        question: str,
        gold: str,
        prediction: str,
        question_type: Optional[str],
        options: Optional[Sequence[str]],
    ) -> str:
        template = JUDGE_PROMPTS[benchmark]
        if benchmark == "longmemeval":
            return template.format(
                question=question,
                question_type=question_type or "UNKNOWN",
                standard_answer=gold,
                generated_answer=prediction,
            )
        if benchmark == "personamem":
            opts = "\n".join(options or [])
            return template.format(
                question=question,
                standard_answer=gold,
                generated_answer=prediction,
                all_options=opts,
            )
        return template.format(
            question=question,
            standard_answer=gold,
            generated_answer=prediction,
        )


class EnsembleJudge:
    """Three-judge majority vote (one primary + two auxiliary).

    Reports accuracy as the average of the three binary judgements.
    ``correct`` exposes both the per-judge results and the majority
    verdict for downstream analysis.
    """

    def __init__(self, judges: Sequence[LLMJudge]) -> None:
        if not judges:
            raise ValueError("EnsembleJudge requires at least one judge")
        self.judges = list(judges)

    def judge(
        self,
        benchmark: str,
        question: str,
        gold: str,
        prediction: str,
        question_type: Optional[str] = None,
        options: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        per_judge: List[JudgeResult] = []
        for j in self.judges:
            per_judge.append(
                j.judge(
                    benchmark=benchmark,
                    question=question,
                    gold=gold,
                    prediction=prediction,
                    question_type=question_type,
                    options=options,
                )
            )
        votes = sum(1 for r in per_judge if r.correct)
        n = len(per_judge)
        return {
            "per_judge": [r.__dict__ for r in per_judge],
            "majority_correct": votes > n // 2,
            "score": votes / n,
        }


def build_default_ensemble(
    primary_model: str = "gpt-4.1-mini",
    aux_models: Sequence[str] = ("gemini-2.5-flash", "gemini-2.5-flash"),
) -> EnsembleJudge:
    judges: List[LLMJudge] = []
    primary = build_llm_client(provider="openai", model=primary_model)
    judges.append(LLMJudge(primary, name=primary_model))
    for m in aux_models:
        provider = "gemini" if "gemini" in m.lower() else "openai"
        try:
            client = build_llm_client(provider=provider, model=m)
            judges.append(LLMJudge(client, name=m))
        except Exception as exc:
            print(f"[precomem] Skipping auxiliary judge {m}: {exc}")
    return EnsembleJudge(judges)
