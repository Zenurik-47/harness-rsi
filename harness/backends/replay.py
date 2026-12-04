"""Replay a recorded episode's tool outputs (no model calls)."""
from __future__ import annotations

import copy

from .base import Backend


class ReplayBackend(Backend):
    name = "replay"

    def __init__(self, results: dict):
        self.results = results or {}

    def generate(self, tool: str, prompt: str, ctx=None, repair: list = None) -> dict:
        item = self.results.get(tool, {})
        output = copy.deepcopy(item.get("output"))
        meta = dict(item.get("meta") or {})
        meta.setdefault("prompt_source", "replay")
        return {"output": output, "raw": item.get("raw", ""), "meta": meta}
