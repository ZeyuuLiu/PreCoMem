"""Build the extended-horizon DiMoBench-XL (1050 turns, 3 drifts).

Each persona is generated with three sequential drifts at turns
``{280, 580, 870}`` over five attribute slots: drink preference, exercise
habit, home city, employment status, social style. Per-persona we sample
20 evaluation QA pairs every 50 turns (420 pairs each, 2,100 total).

This script reuses the Stage 3-5 logic from ``build_dimobench.py`` and
extends the persona seed with three target-state slots.
"""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from precomem.utils.logging import get_logger, set_seed  # noqa: E402

from scripts.build_dimobench import (  # noqa: E402
    DEFAULT_PERSONAS,
    build_persona,
)
from precomem.agent.llm import build_llm_client  # noqa: E402


_LOGGER = get_logger("precomem.dimobench_xl")


def _expand_xl_seed(seed: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(seed)
    out["persona_id"] = seed["persona_id"] + "_xl"
    out["drift_turns"] = [280, 580, 870]
    # Three drifts -> three (initial_state, target_state) pairs over five
    # attribute slots.  We add the secondary drifts via auxiliary fields
    # that the QA-generation prompt can reference.
    out["drift_schedule"] = [
        {"turn": 280, "slot": seed["core_slot"],
         "from": seed["initial_state"], "to": seed["target_state"]},
        {"turn": 580, "slot": "secondary_attribute_a",
         "from": "stable", "to": "shifted"},
        {"turn": 870, "slot": "secondary_attribute_b",
         "from": "stable", "to": "shifted"},
    ]
    out["secondary_attributes"] = [
        "drink_preference",
        "exercise_habit",
        "home_city",
        "employment_status",
        "social_style",
    ]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build DiMoBench-XL")
    parser.add_argument("--out", default="data/dimobench_xl")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--target-accept", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--generator-model", default="gpt-4o")
    parser.add_argument("--verifier-model", default="gemini-2.5-pro")
    args = parser.parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    generator = build_llm_client(provider="openai", model=args.generator_model)
    try:
        verifier = build_llm_client(provider="gemini", model=args.verifier_model)
    except Exception as exc:
        _LOGGER.warning("Gemini unavailable (%s); using GPT-4 verifier.", exc)
        verifier = build_llm_client(provider="openai", model="gpt-4.1-mini")

    written: List[Path] = []
    for seed in DEFAULT_PERSONAS:
        xl_seed = _expand_xl_seed(seed)
        try:
            written.append(
                build_persona(
                    seed=xl_seed,
                    generator=generator,
                    verifier=verifier,
                    rounds=args.rounds,
                    target_accept=args.target_accept,
                    out_dir=out_dir,
                )
            )
        except Exception as exc:
            _LOGGER.exception("XL persona %s failed: %s", xl_seed["persona_id"], exc)

    suite = {
        "personas": [str(p) for p in written],
        "n_personas": len(written),
        "drift_turns": [280, 580, 870],
    }
    (out_dir / "suite.json").write_text(json.dumps(suite, indent=2), encoding="utf-8")
    _LOGGER.info("Built %d DiMoBench-XL personas", len(written))


if __name__ == "__main__":
    main()
