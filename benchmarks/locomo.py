"""LoCoMo loader (Maharana et al., 2024).

Expected JSON format follows the public ``locomo10.json`` dump distributed
with the original benchmark, where each sample has::

    {
        "sample_id": "...",
        "conversation": {
            "session_1": [
                {"speaker": "Alice", "text": "...", "dia_id": "D1:0",
                 "blip_caption": null}, ...
            ],
            "session_2": [...],
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            ...
        },
        "qa": [
            {"question": "...", "answer": "...", "category": 1, "evidence": [...]}
        ]
    }

We tolerate small schema variants (e.g., ``dialogues`` instead of
``conversation``) by inspecting available keys.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from .base import BenchmarkSample, DialogueTurn, QAPair, load_json


_LOCOMO_CATS = {
    1: "single_hop",
    2: "multi_hop",
    3: "temporal",
    4: "open_domain",
    5: "open_domain",  # adversarial / open-domain bucket fallback
}


class LoCoMoLoader:
    name = "locomo"

    @staticmethod
    def load(path: str | Path) -> List[BenchmarkSample]:
        data = load_json(path)
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        if isinstance(data, dict):
            data = [data]
        samples: List[BenchmarkSample] = []
        for idx, sample in enumerate(data):
            sid = str(sample.get("sample_id") or sample.get("id") or idx)
            conv = sample.get("conversation") or sample.get("dialogue") or {}
            turns: List[DialogueTurn] = []
            session_keys = sorted(
                [k for k in conv.keys() if k.startswith("session_") and not k.endswith("_date_time")],
                key=LoCoMoLoader._session_order,
            )
            global_t = 0
            for sk in session_keys:
                ts = conv.get(f"{sk}_date_time")
                for turn in conv[sk]:
                    text = turn.get("text") or turn.get("content") or ""
                    speaker = turn.get("speaker") or turn.get("role") or "user"
                    dia_id = turn.get("dia_id") or turn.get("dialog_id")
                    global_t += 1
                    turns.append(
                        DialogueTurn(
                            turn=global_t,
                            speaker=speaker,
                            text=text,
                            timestamp=ts,
                            session=sk,
                            meta={"dia_id": dia_id} if dia_id else {},
                        )
                    )
            qa_pairs: List[QAPair] = []
            for j, q in enumerate(sample.get("qa", []) or []):
                cat = q.get("category")
                qa_pairs.append(
                    QAPair(
                        qid=f"{sid}::Q{j:04d}",
                        question=q.get("question", ""),
                        answer=str(q.get("answer", "")),
                        category=_LOCOMO_CATS.get(cat) if isinstance(cat, int) else cat,
                        evidence=list(q.get("evidence") or []),
                        meta={"raw_category": cat},
                    )
                )
            samples.append(
                BenchmarkSample(
                    sample_id=sid,
                    dialogue=turns,
                    qa_pairs=qa_pairs,
                    meta={"source": "locomo"},
                )
            )
        return samples

    @staticmethod
    def _session_order(key: str) -> int:
        try:
            return int(key.split("_")[1])
        except (IndexError, ValueError):
            return 0
