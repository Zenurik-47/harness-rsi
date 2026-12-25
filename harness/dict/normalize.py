"""Name normalisation and manual overrides.

PDF variable names are dirty (trailing dots, embedded spaces, truncated
suffixes). The publisher's name is kept on the record; sql_name is the name T4
may use, so it must be a safe SQL identifier.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"
_OVERRIDES_CACHE: dict[str, dict] = {}


def load_overrides(path: str = None) -> dict:
    target = Path(path) if path else KNOWLEDGE_DIR / "seer_overrides.json"
    key = str(target.resolve())
    if key not in _OVERRIDES_CACHE:
        if target.exists():
            with open(target, "r", encoding="utf-8") as fh:
                _OVERRIDES_CACHE[key] = json.load(fh)
        else:
            _OVERRIDES_CACHE[key] = {}
    return _OVERRIDES_CACHE[key]


def normalize_name(name: str) -> str:
    text = (name or "").strip().rstrip(".")
    text = re.sub(r"[^0-9A-Za-z_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "unnamed"
    if text[0].isdigit():
        text = "col_" + text
    return text


def apply_overrides(variables: list) -> list:
    overrides = load_overrides()
    lookup = {k.lower(): v for k, v in overrides.items() if not k.startswith("_")}
    for var in variables:
        patch = lookup.get(var.name.lower()) or lookup.get(var.sql_name.lower())
        if not patch:
            continue
        if patch.get("sql_name"):
            var.sql_name = patch["sql_name"]
        for key in ("dtype", "unit", "label"):
            if patch.get(key):
                setattr(var, key, patch[key])
        if patch.get("aliases"):
            merged = list(dict.fromkeys(list(var.aliases) + list(patch["aliases"])))
            var.aliases = merged
        if patch.get("domain"):
            var.domain = patch["domain"]
        var.confidence = max(var.confidence, 0.9)
    return variables
