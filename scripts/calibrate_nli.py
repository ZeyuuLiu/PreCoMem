"""Fit a scalar temperature ``T`` for the NLI verifier on MNLI matched dev.

Fits ``π_t(m) = softmax(z(c(m), u_t) / T)_contr`` with a scalar
temperature. The resulting value is written to ``configs/default.yaml``
under ``nli.temperature``.

Usage
-----
    python -m scripts.calibrate_nli \
        --model cross-encoder/nli-deberta-v3-base \
        --grid 0.5,0.75,1.0,1.25,1.5,2.0,3.0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_mnli_dev(limit: int = 2000) -> Tuple[List[Tuple[str, str]], List[int]]:
    from datasets import load_dataset

    ds = load_dataset("multi_nli", split="validation_matched")
    pairs: List[Tuple[str, str]] = []
    labels: List[int] = []
    for ex in ds:
        if len(pairs) >= limit:
            break
        if ex["label"] in (0, 1, 2):  # entail/neutral/contradiction
            pairs.append((ex["premise"], ex["hypothesis"]))
            labels.append(int(ex["label"]))
    return pairs, labels


def _nll_at_temperature(
    logits, labels, T: float, contr_idx: int
) -> float:
    import numpy as np

    z = np.asarray(logits, dtype=np.float64) / max(T, 1e-3)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    ll = 0.0
    for i, lab in enumerate(labels):
        ll += float(-1.0 * np.log(max(p[i, lab], 1e-12)))
    return ll / max(len(labels), 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument(
        "--grid",
        default="0.5,0.6,0.75,0.85,1.0,1.15,1.25,1.5,1.75,2.0,2.5,3.0",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "configs" / "default.yaml"),
        help="YAML to update with the chosen temperature",
    )
    args = parser.parse_args()

    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    pairs, labels = _load_mnli_dev(limit=args.limit)
    print(f"Calibrating on {len(pairs)} MNLI matched-dev examples")

    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForSequenceClassification.from_pretrained(args.model)
    mdl.eval()

    id2label = getattr(mdl.config, "id2label", {}) or {}
    contr_idx = 2
    for idx, label in id2label.items():
        if "contr" in str(label).lower():
            contr_idx = int(idx)
            break

    logits: List[List[float]] = []
    with torch.no_grad():
        for i in range(0, len(pairs), 16):
            chunk = pairs[i : i + 16]
            enc = tok(
                [a for a, _ in chunk],
                [b for _, b in chunk],
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            z = mdl(**enc).logits.float().cpu().numpy()
            logits.extend(z.tolist())

    grid = [float(g) for g in args.grid.split(",")]
    best_T, best_nll = 1.0, float("inf")
    for T in grid:
        nll = _nll_at_temperature(logits, labels, T, contr_idx)
        print(f"T={T:.3f}  NLL={nll:.4f}")
        if nll < best_nll:
            best_nll, best_T = nll, T
    print(f"Best T={best_T:.3f}  NLL={best_nll:.4f}")

    # Update YAML in place
    import yaml

    cfg_path = Path(args.out)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("nli", {})["temperature"] = float(best_T)
    with cfg_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Wrote temperature={best_T:.3f} to {cfg_path}")


if __name__ == "__main__":
    main()
