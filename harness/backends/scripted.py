"""Deterministic backend for the demo: each tool has a queue of canned outputs.

The queue length models how many repair rounds the demo needs. When the queue
is exhausted the last item repeats, so a run can never crash on a missing
fixture.
"""
from __future__ import annotations

import copy
import json

from .base import Backend


class ScriptedBackend(Backend):
    name = "scripted"

    def __init__(self, sequences: dict):
        self.sequences = {key: [copy.deepcopy(item) for item in items] for key, items in sequences.items()}
        self.calls = {}

    def generate(self, tool: str, prompt: str, ctx=None, repair: list = None) -> dict:
        seq = self.sequences.get(tool) or [{"output": None}]
        index = self.calls.get(tool, 0)
        item = seq[min(index, len(seq) - 1)]
        self.calls[tool] = index + 1
        output = copy.deepcopy(item.get("output"))
        raw = json.dumps(output, ensure_ascii=False)
        meta = self._meta(
            tool, prompt, raw, "scripted",
            item.get("model_version", f"scripted-{tool.lower()}-v1"),
            tokens_out=max(1, len(raw) // 4),
            prompt_variant=item.get("variant", ""),
            call_index=index,
        )
        return {"output": output, "raw": raw, "meta": meta}
