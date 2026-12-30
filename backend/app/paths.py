"""Data / config path helpers (Windows + Linux)."""

from __future__ import annotations

import os
from pathlib import Path

from app.config import repo_root


def data_root() -> Path:
    env = os.environ.get("PRODUCT_REVIEW_DEMO_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "data"


def raw_dir() -> Path:
    return data_root() / "raw"


def inbound_dir() -> Path:
    return data_root() / "inbound"


def processed_dir() -> Path:
    return data_root() / "processed"


def formula_config_path() -> Path:
    env = os.environ.get("PRODUCT_REVIEW_DEMO_FORMULA")
    if env:
        return Path(env).expanduser().resolve()
    return repo_root() / "config" / "pricing_formula.yaml"


def ensure_data_dirs() -> None:
    for d in (raw_dir(), inbound_dir(), processed_dir()):
        d.mkdir(parents=True, exist_ok=True)
