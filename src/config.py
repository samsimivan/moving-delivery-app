"""Configuration loader with YAML support and env var overrides."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


def _deep_namespace(d: dict[str, Any]) -> SimpleNamespace:
    """Recursively convert nested dicts to SimpleNamespace."""
    ns = SimpleNamespace()
    for k, v in d.items():
        if isinstance(v, dict):
            setattr(ns, k, _deep_namespace(v))
        else:
            setattr(ns, k, v)
    return ns


def _apply_env_overrides(cfg: dict[str, Any]) -> dict[str, Any]:
    """Override config values with SCALPER_<SECTION>_<KEY> env vars."""
    for section, values in cfg.items():
        if not isinstance(values, dict):
            continue
        for key, default in values.items():
            env_key = f"SCALPER_{section.upper()}_{key.upper()}"
            env_val = os.environ.get(env_key)
            if env_val is not None:
                if isinstance(default, bool):
                    cfg[section][key] = env_val.lower() in ("true", "1", "yes")
                elif isinstance(default, int):
                    cfg[section][key] = int(env_val)
                elif isinstance(default, float):
                    cfg[section][key] = float(env_val)
                else:
                    cfg[section][key] = env_val
    return cfg


def load_config(path: str = "config/default.yaml") -> SimpleNamespace:
    """Load config from YAML, apply env overrides, return typed namespace."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    raw = _apply_env_overrides(raw)
    return _deep_namespace(raw)


def config_hash(config: SimpleNamespace) -> str:
    """Return a stable hash of the config for versioning."""
    raw = json.dumps(_ns_to_dict(config), sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _ns_to_dict(ns: SimpleNamespace) -> dict[str, Any]:
    d = {}
    for k, v in vars(ns).items():
        if isinstance(v, SimpleNamespace):
            d[k] = _ns_to_dict(v)
        else:
            d[k] = v
    return d
