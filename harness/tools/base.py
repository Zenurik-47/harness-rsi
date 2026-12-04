"""Base class shared by the five tools."""
from __future__ import annotations

import re
from pathlib import Path

from ..contracts import ToolError, ToolResult

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def render(template: str, **values) -> str:
    return PLACEHOLDER.sub(lambda m: str(values.get(m.group(1), "")), template)


class Tool:
    name = "T?"

    def __init__(self, backend=None):
        self.backend = backend

    def _generate(self, prompt: str, ctx, repair: list = None) -> dict:
        if self.backend is None:
            raise ToolError("TOOL.NO_BACKEND", f"{self.name} has no backend configured")
        return self.backend.generate(self.name, prompt, ctx, repair)

    def run(self, payload: dict, ctx) -> ToolResult:  # pragma: no cover - abstract
        raise NotImplementedError
