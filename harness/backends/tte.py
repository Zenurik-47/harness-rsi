"""Native TTE Agent backend.

TTE exposes task-specific endpoints rather than an OpenAI-compatible chat
completion API:

    T2 -> POST /generate
    T4 -> POST /analyze/pseudocode
    T5 -> POST /analyze/covariates

The tools already render a prompt for the generic backends. This adapter keeps
that prompt for provenance, and takes the structured inputs from ctx.extra so
TTE receives the fields its API expects. TrialSearch keeps its existing
--search-endpoint path; run_task points it at /search when the TTE backend is
selected.
"""
from __future__ import annotations

import ast
import json
import os
import re
import time
import urllib.error
import urllib.request

from .base import Backend, BackendError

_FENCE = re.compile(r"^\s*\x60\x60\x60(?:sql|json)?\s*|\s*\x60\x60\x60\s*$", re.IGNORECASE)


def _json_text(value) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _strip_fence(text: str) -> str:
    return _FENCE.sub("", text).strip()


def _as_protocol(body):
    """Accept the common TTE response wrappers and return a protocol dict."""
    if isinstance(body, str):
        text = _strip_fence(body)
        try:
            body = json.loads(text)
        except json.JSONDecodeError:
            return None
    if isinstance(body, list) and body:
        body = body[0]
    if not isinstance(body, dict):
        return None
    for key in ("protocol", "data", "result", "output"):
        value = body.get(key)
        if isinstance(value, dict):
            return _as_protocol(value)
        if isinstance(value, str) and value.strip().startswith("{"):
            parsed = _as_protocol(value)
            if parsed is not None:
                return parsed
    for key in ("protocol_json", "protocolJson"):
        value = body.get(key)
        if isinstance(value, str):
            parsed = _as_protocol(value)
            if parsed is not None:
                return parsed
    if any(key in body for key in ("question", "eligibility", "schema_version",
                                   "treatments", "primary_outcomes")):
        return body
    return None


def _as_sql(body):
    """Accept SQL under the names used by the TTE analyzer and plain text."""
    if isinstance(body, str):
        return _strip_fence(body) or None
    if isinstance(body, list) and body:
        return _as_sql(body[0])
    if not isinstance(body, dict):
        return None
    for key in ("sql", "cohort_sql", "query", "pseudocode", "code"):
        value = body.get(key)
        if isinstance(value, str) and value.strip():
            return _strip_fence(value)
        if isinstance(value, (dict, list)):
            nested = _as_sql(value)
            if nested:
                return nested
    for key in ("data", "result", "output"):
        value = body.get(key)
        if isinstance(value, (dict, list, str)):
            nested = _as_sql(value)
            if nested:
                return nested
    return None


def _as_covariates(body):
    """Return a list of covariate names from a TTE response."""
    if isinstance(body, str):
        text = body.strip()
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except (ValueError, SyntaxError, json.JSONDecodeError):
                continue
            if isinstance(parsed, list):
                return _as_covariates(parsed)
        values = [line.strip(" -\t") for line in text.splitlines() if line.strip()]
        return values or None
    if isinstance(body, list):
        names = []
        for item in body:
            if isinstance(item, dict):
                name = item.get("name") or item.get("covariate") or item.get("label")
                if name:
                    names.append(str(name))
            elif item is not None:
                names.append(str(item))
        return names or None
    if isinstance(body, dict):
        for key in ("covariates", "data", "result", "output"):
            value = body.get(key)
            if isinstance(value, (list, dict, str)):
                parsed = _as_covariates(value)
                if parsed:
                    return parsed
    return None


class TTEBackend(Backend):
    name = "tte"

    def __init__(self, base_url: str = "https://tteagent.com", timeout_s: int = 120,
                 api_key_env: str = "TTE_API_KEY"):
        self.base_url = (base_url or "https://tteagent.com").rstrip("/")
        self.timeout_s = int(timeout_s)
        self.api_key_env = api_key_env

    @property
    def search_endpoint(self) -> str:
        return f"{self.base_url}/search"

    def _post(self, path: str, payload: dict):
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=_json_text(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        key = os.environ.get(self.api_key_env, "")
        if key:
            request.add_header("Authorization", f"Bearer {key}")
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")[:500]
            raise BackendError("TTE.HTTP", f"POST {path} -> HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendError("TTE.UNREACHABLE", f"POST {path}: {exc}") from exc
        latency_ms = int((time.perf_counter() - start) * 1000)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = raw
        return body, raw, latency_ms

    @staticmethod
    def _extra(ctx) -> dict:
        extra = getattr(ctx, "extra", None) if ctx is not None else None
        if not isinstance(extra, dict):
            raise BackendError("TTE.CONTEXT", "TTE calls need a TaskContext with structured inputs")
        return extra

    def _t2(self, ctx):
        extra = self._extra(ctx)
        task = extra.get("t2_task") or extra.get("task") or {}
        if not isinstance(task, dict) or not task.get("disease"):
            raise BackendError("TTE.CONTEXT", "T2 needs ctx.extra['t2_task'] with disease/treatments")
        treatments = task.get("treatments") or []
        if isinstance(treatments, str):
            treatments = [treatments]
        body, raw, latency_ms = self._post("/generate", {
            "disease": task.get("disease", ""),
            "treatments": list(treatments),
            "stream": False,
        })
        protocol = _as_protocol(body)
        if not isinstance(protocol, dict) or not protocol:
            raise BackendError("TTE.BAD_SHAPE", "POST /generate returned no protocol object")
        return protocol, raw, latency_ms

    def _t4(self, ctx):
        extra = self._extra(ctx)
        protocol = extra.get("protocol") or {}
        if not isinstance(protocol, dict) or not protocol:
            raise BackendError("TTE.CONTEXT", "T4 needs ctx.extra['protocol']")
        bundle = extra.get("t4_bundle") or getattr(ctx, "bundle", None) or {}
        criteria = extra.get("t4_criteria") or getattr(ctx, "criteria", None) or []
        custom = extra.get("tte_custom_data_dict")
        if custom is None:
            custom = {"variables": (bundle or {}).get("variables", []), "criteria": criteria}
        body, raw, latency_ms = self._post("/analyze/pseudocode", {
            "protocol_json": _json_text(protocol),
            "data_type": "seer",
            "custom_data_dict": custom if isinstance(custom, str) else _json_text(custom),
        })
        sql = _as_sql(body)
        if not sql:
            raise BackendError("TTE.BAD_SHAPE", "POST /analyze/pseudocode returned no SQL/pseudocode text")
        return {"sql": sql}, raw, latency_ms

    def _t5(self, ctx):
        extra = self._extra(ctx)
        protocol = extra.get("t5_protocol") or extra.get("protocol") or {}
        if not isinstance(protocol, dict) or not protocol:
            raise BackendError("TTE.CONTEXT", "T5 needs ctx.extra['t5_protocol']")
        body, raw, latency_ms = self._post("/analyze/covariates", {
            "protocol_json": _json_text(protocol),
        })
        covariates = _as_covariates(body)
        if not covariates:
            raise BackendError("TTE.BAD_SHAPE", "POST /analyze/covariates returned no covariate list")
        return {"covariates": covariates}, raw, latency_ms

    def generate(self, tool: str, prompt: str, ctx=None, repair: list = None) -> dict:
        handlers = {"T2": self._t2, "T4": self._t4, "T5": self._t5}
        handler = handlers.get(tool)
        if handler is None:
            raise BackendError("TTE.UNSUPPORTED_TOOL", f"TTE has no adapter for {tool}")
        output, raw, latency_ms = handler(ctx)
        meta = self._meta(
            tool, prompt, raw, "tte", f"tte-{tool.lower()}",
            tokens_out=max(1, len(raw) // 4), latency_ms=latency_ms,
        )
        if repair:
            meta.setdefault("extra", {})["repair_ignored"] = [
                patch.get("rule", "") for patch in repair if isinstance(patch, dict)
            ]
        return {"output": output, "raw": raw, "meta": meta}
