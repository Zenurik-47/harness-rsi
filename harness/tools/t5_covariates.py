"""T5: covariate list for the statistical analysis plan."""
from __future__ import annotations

import ast
import json

from ..contracts import ToolError, ToolResult
from .base import Tool, load_prompt, render


def _parse_list(output):
    if isinstance(output, list):
        return output
    if isinstance(output, dict):
        output = output.get("covariates")
        if isinstance(output, list):
            return output
    if isinstance(output, str):
        text = output.strip()
        for parser in (json.loads, ast.literal_eval):
            try:
                value = parser(text)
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
        prompt = render(
            load_prompt("t5_covariates.txt"),
            DISEASE=protocol.get("question", "")[:160],
            TREATMENTS=", ".join(
                t.get("treatment", "") for t in (protocol.get("treatments") or []) if isinstance(t, dict)
            ),
            PROTOCOL=json.dumps(protocol, ensure_ascii=False)[:2400],
        )
        result = self._generate(prompt, ctx, payload.get("repair"))
        covariates = _parse_list(result.get("output"))
        return ToolResult(tool="T5", output={"covariates": covariates},
                          meta=result.get("meta", {}), raw=result.get("raw", ""))
