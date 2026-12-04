"""T1: trial retrieval over a local registry snapshot (demo corpus).

The real system calls the paper's embedding service; the tool contract is the
same: {disease, top_k} -> candidate trials with provenance ids.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..contracts import ToolResult
from .base import Tool

TOKEN = __import__("re").compile(r"[a-z0-9]+")


def _tokens(text: str) -> list:
    return TOKEN.findall((text or "").lower())


class TrialSearch(Tool):
    name = "T1"

    def __init__(self, trials_path: str = None, backend=None):
        super().__init__(backend)
        path = Path(trials_path) if trials_path else Path(__file__).resolve().parents[2] / "knowledge" / "trials.json"
        self.trials = json.loads(path.read_text(encoding="utf-8")).get("trials", [])

    def run(self, payload: dict, ctx) -> ToolResult:
        disease = payload.get("disease", "")
        top_k = int(payload.get("top_k", 3))
        query = " ".join([disease] + list(payload.get("treatments") or []))
        wanted = set(_tokens(query))
        scored = []
        for trial in self.trials:
            title = set(_tokens(trial.get("title", "")))
            summary = set(_tokens(trial.get("summary", "")))
            inter = set(_tokens(" ".join(trial.get("interventions", []))))
            conds = set(_tokens(" ".join(trial.get("conditions", []))))
            score = 3 * len(wanted & title) + 2 * len(wanted & inter) + len(wanted & summary) + 2 * len(wanted & conds)
            if score:
                scored.append((score, trial))
        scored.sort(key=lambda item: (-item[0], item[1]["nct_id"]))
        hits = []
        for score, trial in scored[:top_k]:
            hits.append({
                "nct_id": trial["nct_id"],
                "title": trial["title"],
                "score": score,
                "why": "token overlap with disease/treatment query",
            })
        return ToolResult(
            tool="T1",
            output={"query": query, "top_k": top_k, "trials": hits},
            meta={"model_version": "bm25-trials-v1", "prompt_source": "local",
                  "prompt_hash": "", "tokens_in": len(wanted), "tokens_out": 0,
                  "latency_ms": 0, "cache_hit": False, "dict_version": ""},
        )
