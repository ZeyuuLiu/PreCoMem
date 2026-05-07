"""Benchmark common types and helpers.

All loaders return a uniform ``BenchmarkSample`` with a chronological
list of ``DialogueTurn``s and a list of ``QAPair``s.  This lets the
runner be benchmark-agnostic.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional


@dataclass
class DialogueTurn:
    turn: int
    speaker: str
    text: str
    timestamp: Optional[str] = None
    session: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def as_user(self) -> bool:
        return self.speaker.lower() in {"user", "speaker_a", "u", "human"}


@dataclass
class QAPair:
    qid: str
    question: str
    answer: str
    category: Optional[str] = None
    options: Optional[List[str]] = None
    evidence: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkSample:
    sample_id: str
    dialogue: List[DialogueTurn]
    qa_pairs: List[QAPair]
    meta: Dict[str, Any] = field(default_factory=dict)


def load_jsonl(path: str | Path) -> Iterator[Dict[str, Any]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_json(path: str | Path) -> Any:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)
