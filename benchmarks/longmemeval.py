"""LongMemEval loader (Wu et al., 2024).

Public format (``longmemeval_s.json``):

    [
        {
            "question_id": "...",
            "question": "...",
            "answer": "...",
            "question_type": "single-session-user",
            "haystack_sessions": [
                [
                    {"role": "user",      "content": "...", "has_answer": true},
                    {"role": "assistant", "content": "...", "has_answer": false},
                    ...
                ],
                ...
            ],
            "haystack_dates": ["2024-01-02 13:00:00", ...],
            "haystack_session_ids": ["...", "..."],
            ...
        },
        ...
    ]

We map the canonical question type tags into the six paper splits
(SSU/SSA/SSP/MS/KU/TR).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .base import BenchmarkSample, DialogueTurn, QAPair, load_json


_TYPE_MAP = {
    "single-session-user": "SSU",
    "single-session-assistant": "SSA",
    "single-session-preference": "SSP",
    "multi-session": "MS",
    "knowledge-update": "KU",
    "temporal-reasoning": "TR",
}


class LongMemEvalLoader:
    name = "longmemeval"

    @staticmethod
    def load(path: str | Path) -> List[BenchmarkSample]:
        data = load_json(path)
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        samples: List[BenchmarkSample] = []
        for idx, item in enumerate(data):
            qid = str(item.get("question_id") or item.get("id") or idx)
            sessions = item.get("haystack_sessions") or []
            dates = item.get("haystack_dates") or [None] * len(sessions)
            session_ids = item.get("haystack_session_ids") or [
                f"S{i+1}" for i in range(len(sessions))
            ]
            turns: List[DialogueTurn] = []
            global_t = 0
            for sid, sdate, session in zip(session_ids, dates, sessions):
                for turn in session:
                    role = turn.get("role") or turn.get("speaker") or "user"
                    text = turn.get("content") or turn.get("text") or ""
                    global_t += 1
                    turns.append(
                        DialogueTurn(
                            turn=global_t,
                            speaker=role,
                            text=text,
                            timestamp=sdate,
                            session=sid,
                            meta={"has_answer": bool(turn.get("has_answer", False))},
                        )
                    )
            qtype_raw = item.get("question_type") or "unknown"
            qtype = _TYPE_MAP.get(qtype_raw, qtype_raw)
            qa = QAPair(
                qid=qid,
                question=item.get("question", ""),
                answer=str(item.get("answer", "")),
                category=qtype,
                meta={"raw_type": qtype_raw},
            )
            samples.append(
                BenchmarkSample(
                    sample_id=qid,
                    dialogue=turns,
                    qa_pairs=[qa],
                    meta={"source": "longmemeval"},
                )
            )
        return samples
