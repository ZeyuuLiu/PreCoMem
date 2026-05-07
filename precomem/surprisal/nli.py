"""Calibrated NLI verifier ``Verif_conf`` (Eq. 21).

Default checkpoint: ``cross-encoder/nli-deberta-v3-base``. Following the
paper, we apply a scalar temperature ``T`` (fitted on the MNLI matched
dev split via ``scripts/calibrate_nli.py``) and read the contradiction
probability as ``softmax(z / T)_contr``.

A keyword-overlap fallback is provided so that the framework remains
runnable without GPU access; users can disable it by setting the
``PRECOMEM_STRICT_NLI=1`` environment variable.
"""

from __future__ import annotations

import math
import os
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

# Many MNLI cross-encoders use the order [contradiction, entailment, neutral];
# DeBERTa-v3-NLI follows [entail, neutral, contradiction]. The verifier
# auto-detects via the model's id2label mapping when available.
_DEFAULT_LABELS = ("entailment", "neutral", "contradiction")


class NLIVerifier:
    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-base",
        temperature: float = 1.0,
        device: str = "auto",
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.temperature = max(float(temperature), 1e-3)
        self.batch_size = batch_size
        self.device = device
        self._model = None
        self._tokenizer = None
        self._contr_idx: int = 2
        self._fallback = False

    # -- backend ------------------------------------------------------
    def _load(self) -> None:
        if self._model is not None or self._fallback:
            return
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if self.device == "auto":
                import torch as _torch

                if _torch.cuda.is_available():
                    self.device = "cuda"
                elif getattr(_torch.backends, "mps", None) and _torch.backends.mps.is_available():
                    self.device = "mps"
                else:
                    self.device = "cpu"
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            id2label = getattr(self._model.config, "id2label", None) or {}
            for idx, label in id2label.items():
                if "contr" in str(label).lower():
                    self._contr_idx = int(idx)
                    break
        except Exception as exc:  # pragma: no cover
            if os.environ.get("PRECOMEM_STRICT_NLI") == "1":
                raise
            print(
                f"[precomem] NLI fallback active (reason: {type(exc).__name__}: {exc})"
            )
            self._fallback = True

    # -- public API ---------------------------------------------------
    def calibrate(self, temperature: float) -> None:
        self.temperature = max(float(temperature), 1e-3)

    def contradict(self, premise: str, hypothesis: str) -> float:
        return self.contradict_batch([(premise, hypothesis)])[0]

    def contradict_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
    ) -> List[float]:
        if not pairs:
            return []
        self._load()
        if self._fallback:
            return [self._heuristic(p, h) for p, h in pairs]
        return self._model_score(pairs)

    # -- model scoring ------------------------------------------------
    def _model_score(self, pairs: Sequence[Tuple[str, str]]) -> List[float]:
        import torch

        out: List[float] = []
        T = self.temperature
        for i in range(0, len(pairs), self.batch_size):
            chunk = pairs[i : i + self.batch_size]
            premises = [p for p, _ in chunk]
            hypotheses = [h for _, h in chunk]
            enc = self._tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self._model(**enc).logits.float() / T
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            out.extend(float(p[self._contr_idx]) for p in probs)
        return out

    # -- heuristic fallback ------------------------------------------
    @staticmethod
    def _tokens(text: str) -> List[str]:
        return [t for t in re.findall(r"[A-Za-z]+", text.lower()) if len(t) > 2]

    _NEG_RE = re.compile(
        r"\b(no|not|never|don'?t|doesn'?t|didn'?t|can'?t|cannot|couldn'?t|won'?t|"
        r"isn'?t|aren'?t|wasn'?t|weren'?t|stopped|quit|deprecated|nope|none)\b",
        re.IGNORECASE,
    )
    _SHIFT_RE = re.compile(
        r"\b(switched|switching|moved|changed|changing|now|anymore|no longer|"
        r"used to|previously)\b",
        re.IGNORECASE,
    )

    def _heuristic(self, premise: str, hypothesis: str) -> float:
        pt = set(self._tokens(premise))
        ht = set(self._tokens(hypothesis))
        if not pt or not ht:
            return 0.0
        overlap = len(pt & ht) / max(len(ht), 1)
        neg = bool(self._NEG_RE.search(hypothesis))
        shift = bool(self._SHIFT_RE.search(hypothesis))
        score = 0.10
        if overlap > 0.15:
            score += 0.45 * overlap
        if neg:
            score += 0.35
        if shift:
            score += 0.20
        # Slight asymmetry: contradicting premise we recall is more salient.
        if neg and overlap > 0.05:
            score = min(score + 0.10, 1.0)
        return float(min(max(score, 0.0), 1.0))


def get_nli_verifier(
    model: str = "cross-encoder/nli-deberta-v3-base",
    temperature: float = 1.0,
    device: str = "auto",
    batch_size: int = 16,
) -> NLIVerifier:
    return NLIVerifier(
        model_name=model,
        temperature=temperature,
        device=device,
        batch_size=batch_size,
    )
