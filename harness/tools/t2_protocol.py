"""T2: protocol JSON generation (ten fields, paper schema)."""
from __future__ import annotations

import json

from ..contracts import ToolError, ToolResult
from .base import Tool, load_prompt, render


class ProtocolGenerator(Tool):
    name = "T2"

    def run(self, payload: dict, ctx) -> ToolResult:
        task = payload.get("task") or {}
        ctx.extra["t2_task"] = task
        criteria = payload.get("criteria") or task.get("criteria") or []
        criteria_text = "\n".join(f"* {c.get('text', '')}" for c in criteria) or "(none provided)"
        references = task.get("references") or []
        reference_lines = []
        for ref in references:
            reference_lines.append(
                f"- {ref.get('nct_id', '')}: {ref.get('title', '')} | "
                f"question: {ref.get('question', '')} | "
                f"selected arms: {', '.join(ref.get('arm_ids') or [])}")
        prompt = render(
            load_prompt("t2_protocol.txt"),
            DISEASE=task.get("disease", ""),
            TREATMENTS=", ".join(task.get("treatments") or []),
            REFERENCES="\n".join(reference_lines) or "(none; design from the request)",
            CRITERIA=criteria_text,
        )
        result = self._generate(prompt, ctx, payload.get("repair"))
        output = result.get("output")
        if isinstance(output, str):
            try:
                output = json.loads(output)
            except json.JSONDecodeError as exc:
                raise ToolError("T2.NOT_JSON", f"output is not JSON: {exc}") from exc
        if not isinstance(output, dict):
            raise ToolError("T2.BAD_SHAPE", "protocol output must be a JSON object")
        return ToolResult(tool="T2", output=output, meta=result.get("meta", {}), raw=result.get("raw", ""))
