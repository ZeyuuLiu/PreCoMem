"""DiMoBench loader.

Each persona file has the structure produced by
``scripts/build_dimobench.py``::

    {
        "persona_id": "persona_a",
        "drift_turns": [200],
        "dialogue": [
            {"turn": 1, "speaker": "user", "text": "...", "session": 1, "phase": "pre"},
            {"turn": 2, "speaker": "assistant", "text": "...", "session": 1, "phase": "pre"},
            ...
        ],
        "qa_pairs": [
            {
                "qid": "Q0001",
                "question": "...",
                "answer": "...",
                "phase": "post-change",
                "category": "current-state inference",
                "interference": "temporal_decoy",
                "evidence": ["D1:5"]
            }
        ]
    }
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from .base import BenchmarkSample, DialogueTurn, QAPair, load_json


class DiMoBenchLoader:
    name = "dimobench"

    @staticmethod
    def load(path: str | Path) -> List[BenchmarkSample]:
        data = load_json(path)
        if isinstance(data, dict) and "personas" in data:
            data = data["personas"]
        if isinstance(data, dict):
            data = [data]
        samples: List[BenchmarkSample] = []
        for idx, persona in enumerate(data):
            sid = str(persona.get("persona_id") or persona.get("id") or idx)
            turns: List[DialogueTurn] = []
            for entry in persona.get("dialogue", []):
                turns.append(
                    DialogueTurn(
                        turn=int(entry.get("turn", 0)),
                        speaker=entry.get("speaker", "user"),
                        text=entry.get("text", ""),
                        timestamp=entry.get("timestamp"),
                        session=str(entry.get("session", "")),
                        meta={"phase": entry.get("phase")},
                    )
                )
            qa_pairs: List[QAPair] = []
            for j, q in enumerate(persona.get("qa_pairs", []) or []):
                qa_pairs.append(
                    QAPair(
                        qid=str(q.get("qid") or f"{sid}::Q{j:04d}"),
                        question=q.get("question", ""),
                        answer=str(q.get("answer", "")),
                        category=q.get("category"),
                        evidence=list(q.get("evidence") or []),
                        meta={
                            "phase": q.get("phase"),
                            "interference": q.get("interference"),
                            "reasoning_type": q.get("reasoning_type"),
                        },
                    )
                )
            samples.append(
                BenchmarkSample(
                    sample_id=sid,
                    dialogue=turns,
                    qa_pairs=qa_pairs,
                    meta={
                        "source": "dimobench",
                        "drift_turns": persona.get("drift_turns", []),
                    },
                )
            )
        return samples
