"""T4: cohort SQL generation over the T3 variable package."""
from __future__ import annotations

from ..contracts import ToolError, ToolResult
from .base import Tool, load_prompt, render


class SqlGenerator(Tool):
    name = "T4"

    def run(self, payload: dict, ctx) -> ToolResult:
        bundle = ctx.bundle or payload.get("bundle") or {}
        criteria = ctx.criteria or payload.get("criteria") or []
        ctx.extra["t4_bundle"] = bundle
        ctx.extra["t4_criteria"] = criteria
        bundle_text = bundle.get("text") or payload.get("bundle_text", "")
        criteria_text = "\n".join(f"{c['id']}: {c['text']}" for c in criteria) or "(none)"
        prompt = render(
            load_prompt("t4_sql.txt"),
            BUNDLE=bundle_text,
            CRITERIA=criteria_text,
        )
        result = self._generate(prompt, ctx, payload.get("repair"))
        output = result.get("output")
        sql = output.get("sql") if isinstance(output, dict) else output
        if not isinstance(sql, str) or not sql.strip():
            raise ToolError("T4.EMPTY_SQL", "generator returned no SQL")
        return ToolResult(tool="T4", output={"sql": sql.strip()}, meta=result.get("meta", {}),
                          raw=result.get("raw", ""))
