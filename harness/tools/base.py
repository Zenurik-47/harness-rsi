"""Base class shared by the five tools."""
from __future__ import annotations

import contextvars
import functools
import re
from pathlib import Path

from ..contracts import ToolError, ToolResult

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
PLACEHOLDER = re.compile(r"\{\{([A-Z0-9_]+)\}\}")
SLOT_PLACEHOLDER = "L3_LEARNED_CONSTRAINTS"

_ACTIVE_CONTEXT = contextvars.ContextVar("harness_active_task_context", default=None)


class PromptTemplate(str):
    """String carrying the prompt file name for L3 slot injection."""

    def __new__(cls, value, name: str = ""):
        obj = super().__new__(cls, value)
        obj.name = name
        return obj


def current_context():
    return _ACTIVE_CONTEXT.get()


def current_extra() -> dict:
    ctx = _ACTIVE_CONTEXT.get()
    if ctx is None:
        return {}
    if isinstance(ctx, dict):
        extra = ctx.get("extra")
    else:
        extra = getattr(ctx, "extra", None)
    return extra if isinstance(extra, dict) else {}


def prompt_slot(ctx, prompt_name: str) -> str:
    """Return the per-episode L3 slot content for ``prompt_name``."""
    if ctx is None:
        return ""
    if isinstance(ctx, dict):
        extra = ctx.get("extra")
        slots = ctx.get("l3_prompt_slots")
    else:
        extra = getattr(ctx, "extra", None)
        slots = extra.get("l3_prompt_slots") if isinstance(extra, dict) else None
    if not isinstance(slots, dict) and isinstance(extra, dict):
        slots = extra.get("l3_prompt_slots")
    if not isinstance(slots, dict) and isinstance(extra, dict):
        overrides = extra.get("l3_overrides")
        if isinstance(overrides, dict) and isinstance(
                overrides.get("prompt_slots"), dict):
            slots = overrides["prompt_slots"]
    if not isinstance(slots, dict):
        return ""
    value = slots.get(prompt_name, "")
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def load_prompt(name: str, overrides=None) -> str:
    text = (PROMPT_DIR / name).read_text(encoding="utf-8")
    slot = ""
    if isinstance(overrides, dict):
        slot = overrides.get(name) or overrides.get(SLOT_PLACEHOLDER) or ""
    elif isinstance(overrides, str):
        slot = overrides
    if slot:
        slot = str(slot)
        if "{{" + SLOT_PLACEHOLDER + "}}" in text:
            text = text.replace("{{" + SLOT_PLACEHOLDER + "}}", slot)
        else:
            text = text.rstrip() + "\n" + slot
    return PromptTemplate(text, name=name)


def render(template: str, **values) -> str:
    if isinstance(template, PromptTemplate):
        prompt_name = getattr(template, "name", "")
        if not str(values.get(SLOT_PLACEHOLDER) or "").strip():
            slot = prompt_slot(current_context(), prompt_name)
            if slot:
                values[SLOT_PLACEHOLDER] = slot
    return PLACEHOLDER.sub(lambda m: str(values.get(m.group(1), "")), template)


class Tool:
    name = "T?"

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        run = cls.__dict__.get("run")
        if run is None or getattr(run, "_l3_context_wrapper", False):
            return

        @functools.wraps(run)
        def _wrapped_run(self, *args, **kw):
            ctx = kw.get("ctx")
            if ctx is None and len(args) >= 2:
                ctx = args[1]
            token = _ACTIVE_CONTEXT.set(ctx)
            try:
                return run(self, *args, **kw)
            finally:
                _ACTIVE_CONTEXT.reset(token)

        _wrapped_run._l3_context_wrapper = True
        cls.run = _wrapped_run

    def __init__(self, backend=None):
        self.backend = backend

    def _slot(self, ctx, prompt_name: str) -> str:
        return prompt_slot(ctx, prompt_name)

    def render_prompt(self, name: str, ctx, **values) -> str:
        if not str(values.get(SLOT_PLACEHOLDER) or "").strip():
            slot = self._slot(ctx, name)
            if slot:
                values[SLOT_PLACEHOLDER] = slot
        return render(load_prompt(name), **values)

    def _generate(self, prompt: str, ctx, repair: list = None) -> dict:
        if self.backend is None:
            raise ToolError("TOOL.NO_BACKEND", f"{self.name} has no backend configured")
        return self.backend.generate(self.name, prompt, ctx, repair)

    def run(self, payload: dict, ctx) -> ToolResult:  # pragma: no cover - abstract
        raise NotImplementedError
