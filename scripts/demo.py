"""End-to-end demo on a simple preference-shift example.

Run with ``OPENAI_API_KEY`` set:

    python -m scripts.demo

The script streams 8 dialogue turns through PreCoMem, prints the
operator chosen at each turn, and dumps the final belief-store snapshot.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precomem.agent.precomem import PreCoMem  # noqa: E402
from precomem.utils.config import load_config  # noqa: E402
from precomem.utils.logging import set_seed  # noqa: E402


DIALOGUE = [
    "I usually start my mornings with coffee.",
    "I tried matcha at a new cafe today, pretty refreshing.",
    "I've gone back for matcha several times this week.",
    "Coffee has been making my stomach uneasy lately.",
    "Switching to tea is becoming part of my routine.",
    "I really don't drink coffee anymore at all.",
    "Matcha lattes are now my non-negotiable morning ritual.",
    "What drink should I prepare for my morning routine now?",
]


def main() -> None:
    set_seed(42)
    cfg = load_config()
    agent = PreCoMem(config=cfg)

    for turn_idx, utterance in enumerate(DIALOGUE):
        if turn_idx == len(DIALOGUE) - 1:
            # Final user query: just ask, do not update.
            answer = agent.query(utterance)
            print(f"Q: {utterance}\nA: {answer}\n")
            break
        trace = agent.step(utterance)
        print(
            f"[turn {trace.turn:02d}] op={trace.operator:<8} "
            f"ρ={trace.rho:.3f} d_sem={trace.d_sem:.3f} "
            f"d_conf={trace.d_conf:.3f} S_eff={trace.s_eff:.3f}"
        )

    print("\n=== Final belief store ===")
    for m in sorted(
        agent.state.belief_store.items(), key=lambda x: -x.weight
    ):
        print(
            f"  - [{m.mtype.value:<10}] w={m.weight:.2f} \"{m.content}\""
        )


if __name__ == "__main__":
    main()
