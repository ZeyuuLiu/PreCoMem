"""PersonaMem-v2 loader (Jiang et al., 2025).

Both 32k and 128k variants share the same shape::

    {
        "persona_id": "...",
        "history": [
            {"role": "user", "content": "...", "session": 1},
            {"role": "assistant", "content": "...", "session": 1},
            ...
        ],
        "questions": [
            {
                "question_id": "...",
                "question": "...",
                "options": ["A. ...", "B. ...", ...],
                "answer": "B",
                "category": "anti_stereotype",
                "answer_text": "...",
                "format": "MCQ"
            },
            ...
        ]
    }

Open-ended questions are accepted as well; ``options`` may be empty.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .base import BenchmarkSample, DialogueTurn, QAPair, load_json


class PersonaMemLoader:
    name = "personamem"

    @staticmethod
    def load(path: str | Path) -> List[BenchmarkSample]:
        data = load_json(path)
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        if isinstance(data, dict):
            data = [data]
        samples: List[BenchmarkSample] = []
        for idx, persona in enumerate(data):
            sid = str(persona.get("persona_id") or persona.get("id") or idx)
            history = persona.get("history") or persona.get("dialogue") or []
            turns: List[DialogueTurn] = []
            for t, turn in enumerate(history, start=1):
                turns.append(
                    DialogueTurn(
                        turn=t,
                        speaker=turn.get("role") or turn.get("speaker") or "user",
                        text=turn.get("content") or turn.get("text") or "",
                        timestamp=turn.get("timestamp"),
                        session=str(turn.get("session", "")),
                    )
                )
            qa_pairs: List[QAPair] = []
            for j, q in enumerate(persona.get("questions") or []):
                opts = q.get("options") or q.get("choices") or []
                qa_pairs.append(
                    QAPair(
                        qid=str(q.get("question_id") or f"{sid}::Q{j:04d}"),
                        question=q.get("question", ""),
                        answer=str(q.get("answer") or q.get("answer_text") or ""),
                        category=q.get("category"),
                        options=list(opts) if opts else None,
                        meta={"format": q.get("format", "MCQ" if opts else "OPEN")},
                    )
                )
            samples.append(
                BenchmarkSample(
                    sample_id=sid,
                    dialogue=turns,
                    qa_pairs=qa_pairs,
                    meta={"source": "personamem"},
                )
            )
        return samples
