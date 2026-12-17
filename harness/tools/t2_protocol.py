"""T2: protocol JSON generation (ten fields, paper schema)."""
from __future__ import annotations

import json
import re

from ..contracts import ToolError, ToolResult
from .base import Tool, load_prompt, render


def _strip_fence(text: str) -> str:
    """Extract the first fenced answer, ignoring surrounding commentary."""
    text = (text or "").strip()
    match = re.search(r"```(?:[A-Za-z0-9_+-]+[ \t]*\r?\n|(?:sql|json|python)\s+)?"
                      r"(.*?)(?:```|\Z)", text, re.S | re.I)
    return match.group(1).strip() if match else text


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
        ctx.extra["last_t2"] = output
        if isinstance(output, str):
            text = _strip_fence(output)
            try:
                output = json.loads(text)
            except json.JSONDecodeError:
                start, end = text.find("{"), text.rfind("}")
                if start < 0:
                    raise ToolError("T2.NOT_JSON", "output is not JSON")
                candidates = []
                tail = text[start:].rstrip()
                if not tail.endswith("}"):
                    candidates.append(tail.rstrip(",") + "\n}")
                if end > start:
                    candidates.append(text[start:end + 1])
                parsed = None
                last_exc = None
                for cand in candidates:
                    try:
                        parsed = json.loads(cand)
                        break
                    except json.JSONDecodeError as exc:
                        last_exc = exc
                if parsed is None:
                    raise ToolError("T2.NOT_JSON", f"output is not JSON: {last_exc}") from last_exc
                output = parsed
        if not isinstance(output, dict):
            raise ToolError("T2.BAD_SHAPE", "protocol output must be a JSON object")
        if output.get("eligibility") and not isinstance(output["eligibility"], str):
            raise ToolError("T2.BAD_SHAPE", "eligibility must be text")
        return ToolResult(tool="T2", output=output, meta=result.get("meta", {}), raw=result.get("raw", ""))
