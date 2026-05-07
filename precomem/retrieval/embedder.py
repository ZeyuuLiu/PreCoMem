"""Dense embedding back-ends.

The default embedder loads ``Qwen/Qwen3-Embedding-0.6B`` via
``sentence-transformers``. A deterministic ``HashingEmbedder`` is provided
as a CPU-only fallback so that the framework remains runnable without
heavy model downloads (useful for smoke tests and double-blind review
machines).
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Iterable, List, Optional

import numpy as np


class Embedder:
    """Abstract base class."""

    dim: int

    def encode(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        raise NotImplementedError


class HashingEmbedder(Embedder):
    """Deterministic, dependency-free embedding for offline / smoke runs.

    It uses byte-level hashed token mixing and is *not* meant to compete
    with the real Qwen3 embeddings; it merely keeps semantic ranking
    coherent and reproducible when transformers / GPUs are unavailable.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> np.ndarray:
        if not text:
            return np.zeros(self.dim, dtype=np.float32)
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = text.lower().split()
        for tok in tokens:
            h = int.from_bytes(
                hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(),
                "little",
                signed=False,
            )
            idx = h % self.dim
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vec[idx] += sign
        return vec

    def encode(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        out = np.stack([self._embed_one(t) for t in texts], axis=0)
        if normalize:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms[norms < 1e-9] = 1.0
            out = out / norms
        return out


class SentenceTransformersEmbedder(Embedder):
    """Wrapper around ``sentence_transformers`` (loads Qwen3 by default)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        device: str = "auto",
        max_seq_len: int = 512,
        batch_size: int = 32,
        cache_dir: Optional[str] = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            try:
                import torch

                if torch.cuda.is_available():
                    device = "cuda"
                elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            except ImportError:
                device = "cpu"
        self.device = device
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device, cache_folder=cache_dir)
        self.model.max_seq_length = max_seq_len
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )


def get_embedder(
    provider: str = "huggingface",
    model: str = "Qwen/Qwen3-Embedding-0.6B",
    device: str = "auto",
    max_seq_len: int = 512,
    batch_size: int = 32,
    fallback_dim: int = 256,
) -> Embedder:
    """Factory that prefers Qwen3 embeddings and falls back to hashing."""
    if provider in {"huggingface", "sentence-transformers", "qwen3"}:
        try:
            return SentenceTransformersEmbedder(
                model_name=model,
                device=device,
                max_seq_len=max_seq_len,
                batch_size=batch_size,
            )
        except Exception as exc:  # pragma: no cover - depends on env
            if os.environ.get("PRECOMEM_STRICT_EMBEDDER") == "1":
                raise
            print(
                f"[precomem] Falling back to HashingEmbedder "
                f"(reason: {type(exc).__name__}: {exc})"
            )
            return HashingEmbedder(dim=fallback_dim)
    if provider == "hashing":
        return HashingEmbedder(dim=fallback_dim)
    raise ValueError(f"Unknown embedding provider: {provider}")


def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity for already-normalised vectors."""
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[None, :]
    a_norm = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    b_norm = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-9)
    return a_norm @ b_norm.T


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=axis, keepdims=True), 1e-12)
