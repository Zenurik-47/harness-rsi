"""T3: eligibility -> criterion ids -> variable bundle (deterministic, no model call).

This is the hard ordering point: T4 may only use the columns that appear here.
"""
from __future__ import annotations

import re

from ..contracts import ToolResult
from ..dict.index import build_bundle
from .base import Tool

BULLET_RE = re.compile(r"^(?:[\*\-\u2022\u2023\u25e6]+|\d+[.)])\s*")
PLACEHOLDERS = {
    "", "none", "none specified", "n/a", "na", "not applicable", "nil",
    "no exclusion criteria", "no exclusions", "-", "--",
}


def _clean_criterion(raw: str) -> str:
    text = (raw or "").strip()
    while True:
        stripped = BULLET_RE.sub("", text).strip()
        if not stripped or stripped == text:
            text = stripped
            break
        text = stripped
    normalized = text.lower().rstrip(".。").strip()
    if not text or normalized in PLACEHOLDERS:
        return ""
    return text


def parse_criteria(eligibility: str) -> list:
    criteria = []
    section = None
    counters = {"inclusion": 0, "exclusion": 0}
    for raw in (eligibility or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        lowered = line.lower()
        if "inclusion criteria" in lowered:
            section = "inclusion"
            continue
        if "exclusion criteria" in lowered:
            section = "exclusion"
            continue
        text = _clean_criterion(line)
        if not text or section is None:
            continue
        counters[section] += 1
        prefix = "INC" if section == "inclusion" else "EXC"
        criteria.append({
            "id": f"{prefix}-{counters[section]}",
            "type": section,
            "text": text,
        })
    return criteria


class CodeMapper(Tool):
    name = "T3"

    def __init__(self, dictionary, budget_tokens: int = 1500, backend=None,
                 extra_synonyms=None):
        super().__init__(backend)
        self.dictionary = dictionary
        self.budget_tokens = budget_tokens
        self.extra_synonyms = extra_synonyms

    def run(self, payload: dict, ctx) -> ToolResult:
        protocol = payload.get("protocol") or {}
        criteria = payload.get("criteria") or parse_criteria(protocol.get("eligibility", ""))
        budget_tokens = self.budget_tokens
        extra_synonyms = self.extra_synonyms
        extra = getattr(ctx, "extra", None) if ctx is not None else None
        if isinstance(extra, dict):
            overrides = extra.get("l3_overrides")
            if isinstance(overrides, dict):
                if extra_synonyms is None and overrides.get("t3_synonyms") is not None:
                    extra_synonyms = overrides.get("t3_synonyms")
                params = overrides.get("params")
                if isinstance(params, dict) and "budget_tokens" in params:
                    try:
                        budget_tokens = int(params["budget_tokens"])
                    except (TypeError, ValueError):
                        pass
            if extra_synonyms is None and extra.get("t3_synonyms") is not None:
                extra_synonyms = extra.get("t3_synonyms")
        bundle = build_bundle(
            criteria,
            self.dictionary.variables,
            dict_version=self.dictionary.dict_version,
            dataset=self.dictionary.dataset,
            budget_tokens=budget_tokens,
            extra_synonyms=extra_synonyms,
        )
        ctx.bundle = bundle
        ctx.criteria = criteria
        return ToolResult(
            tool="T3",
            output={"criteria": criteria, "bundle": bundle, "text": bundle.get("text", "")},
            meta={
                "model_version": "dict-index-bm25-v1",
                "prompt_source": "local",
                "prompt_hash": "",
                "tokens_in": 0,
                "tokens_out": bundle.get("tokens_est", 0),
                "latency_ms": 0,
                "cache_hit": False,
                "dict_version": self.dictionary.dict_version,
            },
        )
