"""T5: covariate list for the statistical analysis plan."""
from __future__ import annotations

import ast
import json

from ..contracts import ToolError, ToolResult
from .base import Tool, load_prompt, render
from .t2_protocol import _strip_fence


def _parse_list(output):
    if isinstance(output, list):
        return output
    if isinstance(output, dict):
        output = output.get("covariates")
        if isinstance(output, list):
            return output
    if isinstance(output, str):
        text = _strip_fence(output)
        candidates = [text]
        start, end = text.find("["), text.rfind("]")
        if start != -1 and end > start:
            candidates.append(text[start:end + 1])
        for candidate in candidates:
            for parser in (json.loads, ast.literal_eval):
                try:
                    value = parser(candidate)
                except (ValueError, SyntaxError, json.JSONDecodeError):
                    continue
                if isinstance(value, list):
                    return value
    raise ToolError("T5.NOT_LIST", "covariates must be a list of strings")


class CovariateExtractor(Tool):
    name = "T5"

    def run(self, payload: dict, ctx) -> ToolResult:
        protocol = payload.get("protocol") or {}
        ctx.extra["t5_protocol"] = protocol
        treatments = protocol.get("treatments")
        if not isinstance(treatments, list):
            treatments = []
        prompt = render(
            load_prompt("t5_covariates.txt"),
            DISEASE=str(protocol.get("question") or "")[:160],
            TREATMENTS=", ".join(
                str(t.get("treatment") or "") for t in treatments if isinstance(t, dict)
            ),
            PROTOCOL=json.dumps(protocol, ensure_ascii=False)[:2400],
        )
        result = self._generate(prompt, ctx, payload.get("repair"))
        output = result.get("output")
        ctx.extra["last_t5"] = output
        covariates = _parse_list(output)
        return ToolResult(tool="T5", output={"covariates": covariates},
                          meta=result.get("meta", {}), raw=result.get("raw", ""))
