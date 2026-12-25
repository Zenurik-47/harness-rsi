"""Replay a recorded episode's tool outputs (no model calls)."""
from __future__ import annotations

import copy

from .base import Backend


class ReplayBackend(Backend):
    name = "replay"

    def __init__(self, results: dict):
        self.results = results or {}
        self.calls = {}

    def _sequence(self, tool: str) -> list:
        items = []
        for index, (key, value) in enumerate(self.results.items()):
            if key == tool:
                order = (0, 0, index)
            elif key == f"{tool}_repair":
                order = (0, 1, index)
            elif key.startswith(f"{tool}_round"):
                suffix = key[len(tool) + len("_round"):]
                try:
                    number = int(suffix)
                except ValueError:
                    number = 10 ** 6 + index
                order = (1, number, index)
            else:
                continue
            items.append((order, value))
        items.sort(key=lambda item: item[0])
        return [value for _, value in items]

    def generate(self, tool: str, prompt: str, ctx=None, repair: list = None) -> dict:
        sequence = self._sequence(tool) or [{}]
        index = self.calls.get(tool, 0)
        item = sequence[min(index, len(sequence) - 1)]
        self.calls[tool] = index + 1
        output = copy.deepcopy(item.get("output"))
        meta = dict(item.get("meta") or {})
        meta.setdefault("prompt_source", "replay")
        return {"output": output, "raw": item.get("raw", ""), "meta": meta}
