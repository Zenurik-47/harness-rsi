"""Shared fixtures for tests: dictionary, bundle, dataset."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "fixtures"


def fixture(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def task() -> dict:
    return json.loads(fixture("task_s1.json"))


def protocol() -> dict:
    return json.loads(fixture("t2_ok.json"))


_CACHE = {}


def dictionary():
    if "dict" not in _CACHE:
        from harness.dict.model import load_dictionary
        _CACHE["dict"] = load_dictionary(ROOT / "knowledge" / "seer_vars.json")
    return _CACHE["dict"]


def bundle():
    if "bundle" not in _CACHE:
        from harness.dict.index import build_bundle
        d = dictionary()
        _CACHE["bundle"] = build_bundle(task()["criteria"], d.variables,
                                        dict_version=d.dict_version, dataset=d.dataset)
    return _CACHE["bundle"]


def prepared():
    if "prepared" not in _CACHE:
        from harness.dataset import build
        _CACHE["prepared"] = build(bundle(), {"expected_eligible": 12})
    return _CACHE["prepared"]
