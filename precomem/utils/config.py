"""Configuration loader for PreCoMem.

The default YAML in ``configs/default.yaml`` documents every field. Users
may override individual fields via CLI flags or by passing a custom YAML.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def _deep_update(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``extra`` into ``base`` without mutating ``base``."""
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Config:
    """Lightweight nested-dict wrapper with attribute access."""

    def __init__(self, data: Dict[str, Any]):
        self._data = data

    def __getattr__(self, key: str) -> Any:
        if key.startswith("_"):
            raise AttributeError(key)
        if key not in self._data:
            raise AttributeError(f"Unknown config key: {key}")
        value = self._data[key]
        if isinstance(value, dict):
            return Config(value)
        return value

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        value = self._data.get(key, default)
        if isinstance(value, dict):
            return Config(value)
        return value

    def to_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._data)

    def update(self, overrides: Dict[str, Any]) -> "Config":
        return Config(_deep_update(self._data, overrides))

    def __repr__(self) -> str:
        return f"Config({self._data!r})"


def load_config(
    path: Optional[str | os.PathLike] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Config:
    """Load YAML config; merge with default and optional CLI overrides."""
    with _DEFAULT_PATH.open("r", encoding="utf-8") as f:
        merged: Dict[str, Any] = yaml.safe_load(f) or {}

    if path is not None:
        with Path(path).open("r", encoding="utf-8") as f:
            user_cfg: Dict[str, Any] = yaml.safe_load(f) or {}
        merged = _deep_update(merged, user_cfg)

    if overrides:
        merged = _deep_update(merged, overrides)

    return Config(merged)
