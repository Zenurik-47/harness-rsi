"""T1: trial retrieval over a registry snapshot or a remote search endpoint.

The real system encodes each trial question with an embedding model and ranks
by cosine similarity. The local demo uses a deterministic token index but keeps
the same output contract: every candidate carries its question and its arms, so
the researcher can combine arms across records into a new comparison.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..contracts import ToolError, ToolResult
from .base import Tool

TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list:
    return TOKEN.findall((text or "").lower())


_PLACEHOLDER_NAMES = {
    "", "n/a", "na", "none", "null", "unknown", "not applicable", "not available",
    "unnamed arm", "-", "--",
}


def _clean_name(value) -> str:
    """Return a usable treatment name, or an empty string for a placeholder."""
    name = " ".join(str(value or "").split())
    if name.lower().strip(" .:-") in _PLACEHOLDER_NAMES:
        return ""
    return name


def _modality(name: str) -> str:
    low = (name or "").lower()
    if "mastectomy" in low:
        return "mastectomy"
    if any(word in low for word in ("breast-conserving", "lumpectomy", "bcs")):
        return "bcs"
    return "other"


def _arms_from_treatments(raw: dict, index: int) -> list:
    entries = []
    for item in raw.get("treatments") or raw.get("interventions") or []:
        if isinstance(item, dict):
            name = _clean_name(
                item.get("group") or item.get("name") or item.get("treatment"))
            detail = _clean_name(item.get("treatment") or item.get("description"))
        else:
            name = _clean_name(item)
            detail = ""
        if name:
            entries.append((name, detail))
    arms = []
    for offset, (name, detail) in enumerate(entries):
        arms.append({
            "id": f"{index}{chr(97 + offset)}",
            "name": name,
            "description": detail,
            "modality": _modality(name),
            "age_floor": 40,
        })
    return arms


def _normalise_trial(raw: dict, index: int) -> dict:
    question = str(raw.get("question") or raw.get("summary") or raw.get("title") or "")
    arms = []
    for arm in raw.get("arms") or []:
        if not isinstance(arm, dict):
            continue
        name = _clean_name(arm.get("name"))
        if not name:
            continue
        item = dict(arm)
        item["name"] = name
        arms.append(item)
    if not arms:
        arms = _arms_from_treatments(raw, index)
    for offset, arm in enumerate(arms):
        arm.setdefault("id", f"{index}{chr(97 + offset)}")
        arm.setdefault("modality", _modality(str(arm.get("name", ""))))
        arm.setdefault("age_floor", 65 if "65" in question else 40)
    return {
        "nct_id": str(raw.get("nct_id") or raw.get("id") or raw.get("trial_id") or f"TRIAL-{index}"),
        "title": str(raw.get("title") or ""),
        "question": question,
        "summary": str(raw.get("summary") or ""),
        "conditions": list(raw.get("conditions") or []),
        "interventions": list(raw.get("interventions") or []),
        "treatments": [name for name in (raw.get("treatments") or [])],
        "arms": arms,
        "score": raw.get("score", 0),
    }


class TrialSearch(Tool):
    name = "T1"

    def __init__(self, trials_path: str = None, backend=None, endpoint: str = "",
                 timeout_s: int = 30, api_key_env: str = "TTE_API_KEY"):
        super().__init__(backend)
        path = Path(trials_path) if trials_path else Path(__file__).resolve().parents[2] / "knowledge" / "trials.json"
        self.trials = json.loads(path.read_text(encoding="utf-8")).get("trials", [])
        self.endpoint = (endpoint or "").strip()
        self.timeout_s = int(timeout_s)
        self.api_key_env = api_key_env

    def run(self, payload: dict, ctx) -> ToolResult:
        disease = str(payload.get("disease", "") or "")
        top_k = int(payload.get("top_k", 3))
        if self.endpoint:
            return self._remote(disease, top_k)
        return self._local(disease, payload.get("treatments") or [], top_k)

    def _local(self, disease: str, treatments: list, top_k: int) -> ToolResult:
        start = time.perf_counter()
        query = " ".join([disease] + list(treatments or []))
        wanted = set(_tokens(query))
        scored = []
        for trial in self.trials:
            title = set(_tokens(trial.get("title", "")))
            summary = set(_tokens(trial.get("summary", "")))
            inter = set(_tokens(" ".join(trial.get("interventions", []))))
            conds = set(_tokens(" ".join(trial.get("conditions", []))))
            score = (3 * len(wanted & title) + 2 * len(wanted & inter)
                     + len(wanted & summary) + 2 * len(wanted & conds))
            if score:
                scored.append((score, trial))
        scored.sort(key=lambda item: (-item[0], item[1]["nct_id"]))
        hits = []
        for score, trial in scored[:top_k]:
            hit = dict(trial)
            hit["score"] = score
            hit["why"] = "token overlap with disease/treatment query"
            hits.append(hit)
        latency_ms = int((time.perf_counter() - start) * 1000)
        return ToolResult(
            tool="T1",
            output={"query": query, "top_k": top_k, "source": "local-registry", "trials": hits},
            meta={"model_version": "bm25-trials-v1", "prompt_source": "local",
                  "prompt_hash": "", "tokens_in": len(wanted), "tokens_out": 0,
                  "latency_ms": latency_ms, "cache_hit": False, "dict_version": ""},
        )

    def _remote(self, disease: str, top_k: int) -> ToolResult:
        start = time.perf_counter()
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps({"disease": disease, "top_k": top_k}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        key = os.environ.get(self.api_key_env, "")
        if key:
            request.add_header("Authorization", f"Bearer {key}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raise ToolError("T1.SEARCH_FAILED", f"HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ToolError("T1.SEARCH_FAILED", str(exc)) from exc
        raw = body if isinstance(body, list) else (
            body.get("trials") or body.get("results") or body.get("data") or [])
        if not isinstance(raw, list) or not raw:
            raise ToolError("T1.NO_RESULTS", "search endpoint returned no trials")
        hits = [_normalise_trial(item, index + 1) for index, item in enumerate(raw[:top_k])]
        latency_ms = int((time.perf_counter() - start) * 1000)
        return ToolResult(
            tool="T1",
            output={"query": disease, "top_k": top_k, "source": self.endpoint, "trials": hits},
            meta={"model_version": "remote-search", "prompt_source": "remote",
                  "prompt_hash": "", "tokens_in": len(_tokens(disease)), "tokens_out": 0,
                  "latency_ms": latency_ms, "cache_hit": False, "dict_version": ""},
        )
