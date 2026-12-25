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


def _protocol_summary(protocol: dict) -> str:
    parts = []
    eligibility = protocol.get("eligibility")
    if isinstance(eligibility, str) and eligibility.strip():
        parts.append("Eligibility:\n" + eligibility.strip())
    measures = []
    for item in protocol.get("primary_outcomes") or []:
        if isinstance(item, dict):
            measure = item.get("measure") or item.get("description") or item.get("name")
        else:
            measure = item
        if measure and str(measure).strip():
            text = str(measure).strip()
            if text not in measures:
                measures.append(text)
    if measures:
        parts.append("Primary outcomes: " + "; ".join(measures))
    return "\n".join(parts)[:800]


class CovariateExtractor(Tool):
    name = "T5"

    def run(self, payload: dict, ctx) -> ToolResult:
        protocol = payload.get("protocol") or {}
        ctx.extra["t5_protocol"] = protocol
        disease = ((ctx.extra.get("t2_task") or {}).get("disease")
                   or str(protocol.get("question") or "")[:160])
        treatments = protocol.get("treatments")
        if not isinstance(treatments, list):
            treatments = []
        prompt = render(
            load_prompt("t5_covariates.txt"),
            DISEASE=disease,
            TREATMENTS=", ".join(
                str(t.get("treatment") or "") for t in treatments if isinstance(t, dict)
            ),
            PROTOCOL=json.dumps(protocol, ensure_ascii=False)[:2400],
            PROTOCOL_SUMMARY=_protocol_summary(protocol),
        )
        result = self._generate(prompt, ctx, payload.get("repair"))
        output = result.get("output")
        ctx.extra["last_t5"] = output
        covariates = _parse_list(output)
        return ToolResult(tool="T5", output={"covariates": covariates},
                          meta=result.get("meta", {}), raw=result.get("raw", ""))
