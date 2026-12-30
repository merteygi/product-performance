"""Named formula-weight presets (Default from YAML + user-saved custom)."""

from __future__ import annotations

import json
import re
from typing import Any

from app.paths import data_root
from app.timeutil import now_iso_amsterdam

DEFAULT_PRESET_NAME = "Default"


def presets_path():
    return data_root() / "weight_presets.json"


def _empty_store() -> dict[str, Any]:
    return {"presets": {}, "last_active": DEFAULT_PRESET_NAME}


def load_store() -> dict[str, Any]:
    path = presets_path()
    if not path.is_file():
        return _empty_store()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return _empty_store()
    if not isinstance(raw, dict):
        return _empty_store()
    presets = raw.get("presets") or {}
    if not isinstance(presets, dict):
        presets = {}
    return {
        "presets": presets,
        "last_active": str(raw.get("last_active") or DEFAULT_PRESET_NAME),
    }


def save_store(store: dict[str, Any]) -> None:
    path = presets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(store, indent=2, default=str), encoding="utf-8")


def default_weights(cfg_weights: dict[str, float]) -> dict[str, float]:
    return {k: float(v) for k, v in (cfg_weights or {}).items()}


def list_preset_names(cfg_weights: dict[str, float] | None = None) -> list[str]:
    store = load_store()
    names = [DEFAULT_PRESET_NAME]
    for name in sorted(store["presets"].keys(), key=str.lower):
        if name != DEFAULT_PRESET_NAME:
            names.append(name)
    return names


def get_preset_weights(name: str, cfg_weights: dict[str, float]) -> dict[str, float]:
    """Return weights for preset; Default always mirrors current YAML."""
    base = default_weights(cfg_weights)
    if not name or name == DEFAULT_PRESET_NAME:
        return base
    store = load_store()
    entry = store["presets"].get(name)
    if not entry or not isinstance(entry, dict):
        return base
    saved = entry.get("weights") or {}
    # Keep YAML keys; fall back to default for missing keys
    out = dict(base)
    for k in out:
        if k in saved:
            try:
                out[k] = float(saved[k])
            except (TypeError, ValueError):
                pass
    return out


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r"\s+", " ", (name or "").strip())
    return cleaned[:64]


def save_preset(name: str, weights: dict[str, float], *, overwrite: bool = False) -> str:
    """
    Save a custom preset. Returns the stored name.
    Raises ValueError on invalid / duplicate name (unless overwrite).
    """
    cleaned = _sanitize_name(name)
    if not cleaned:
        raise ValueError("Preset name is required.")
    if cleaned.lower() == DEFAULT_PRESET_NAME.lower():
        raise ValueError(f'"{DEFAULT_PRESET_NAME}" is reserved — pick another name.')
    store = load_store()
    if cleaned in store["presets"] and not overwrite:
        raise ValueError(f'Preset "{cleaned}" already exists. Choose a unique name or overwrite.')
    store["presets"][cleaned] = {
        "weights": {k: float(v) for k, v in weights.items()},
        "saved_at": now_iso_amsterdam(),
        "builtin": False,
    }
    store["last_active"] = cleaned
    save_store(store)
    return cleaned


def delete_preset(name: str) -> None:
    cleaned = _sanitize_name(name)
    if not cleaned or cleaned.lower() == DEFAULT_PRESET_NAME.lower():
        raise ValueError(f'Cannot delete "{DEFAULT_PRESET_NAME}".')
    store = load_store()
    if cleaned not in store["presets"]:
        raise ValueError(f'Preset "{cleaned}" not found.')
    del store["presets"][cleaned]
    if store.get("last_active") == cleaned:
        store["last_active"] = DEFAULT_PRESET_NAME
    save_store(store)


def set_last_active(name: str) -> None:
    store = load_store()
    store["last_active"] = _sanitize_name(name) or DEFAULT_PRESET_NAME
    save_store(store)


def last_active_name() -> str:
    store = load_store()
    name = str(store.get("last_active") or DEFAULT_PRESET_NAME)
    if name != DEFAULT_PRESET_NAME and name not in store["presets"]:
        return DEFAULT_PRESET_NAME
    return name
