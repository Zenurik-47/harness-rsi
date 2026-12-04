"""Shared data structures: tool contract, verdicts, trace, task context.

Shapes follow 方案文档/Harness落地实施方案_V0-V2.md §2.7. Everything is a plain
dataclass or dict so an episode can be dumped to JSON without extra adapters.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any


class ToolError(Exception):
    """Structured tool failure (contract §2.1)."""

    def __init__(self, code: str, detail: str = "", retryable: bool = False):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.retryable = retryable

    def to_dict(self) -> dict:
        return {"code": self.code, "detail": self.detail, "retryable": self.retryable}


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Meta:
    model_version: str = "scripted-v1"
    prompt_hash: str = ""
    prompt_source: str = "scripted"  # paper | harness | scripted
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    cache_hit: bool = False
    dict_version: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_version": self.model_version,
            "prompt_hash": self.prompt_hash,
            "prompt_source": self.prompt_source,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "latency_ms": self.latency_ms,
            "cache_hit": self.cache_hit,
            "dict_version": self.dict_version,
            "extra": self.extra,
        }


@dataclass
class ToolResult:
    tool: str
    output: Any
    meta: Meta = field(default_factory=Meta)
    raw: str = ""

    def to_dict(self) -> dict:
        meta = self.meta.to_dict() if hasattr(self.meta, "to_dict") else dict(self.meta or {})
        return {
            "tool": self.tool,
            "output": self.output,
            "meta": meta,
            "raw": self.raw,
        }


@dataclass
class Finding:
    """One assertion outcome."""

    assertion: str
    status: str  # pass | fail | warn | skip
    code: str = ""
    message: str = ""
    where: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "assertion": self.assertion,
            "status": self.status,
            "code": self.code,
            "message": self.message,
            "where": self.where,
        }


@dataclass
class Verdict:
    target: str  # e.g. "T4"
    findings: list = field(default_factory=list)

    def add(self, assertion: str, status: str, message: str = "", code: str = "", **where) -> None:
        self.findings.append(Finding(assertion, status, code, message, where))

    @property
    def failures(self) -> list:
        return [f for f in self.findings if f.status == "fail"]

    @property
    def warnings(self) -> list:
        return [f for f in self.findings if f.status == "warn"]

    @property
    def skipped(self) -> list:
        return [f for f in self.findings if f.status == "skip"]

    @property
    def status(self) -> str:
        if self.failures:
            return "fail"
        if any(f.status == "pass" for f in self.findings):
            return "warn" if self.warnings else "pass"
        return "skip"

    @property
    def codes(self) -> list:
        return [f.code for f in self.failures if f.code]

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "status": self.status,
            "findings": [f.to_dict() for f in self.findings],
        }

    def summary(self) -> str:
        bits = [f"{f.assertion}:{f.status}" for f in self.findings]
        return f"{self.target} [{self.status}] " + " ".join(bits)


@dataclass
class TaskContext:
    """Per-episode context handed to every tool and verifier."""

    data_dict: dict = field(default_factory=dict)
    dicts: list = field(default_factory=list)
    bundle: Any = None
    criteria: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    out_dir: str = ".tmp/out"
    extra: dict = field(default_factory=dict)

    def log(self, kind: str, tool: str = "", status: str = "", detail: str = "", ms: int = 0) -> dict:
        event = {
            "seq": len(self.trace) + 1,
            "kind": kind,
            "tool": tool,
            "status": status,
            "detail": detail,
            "ms": ms,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.trace.append(event)
        return event


def dumps(obj: Any, indent: int = 2) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=indent, default=str)
