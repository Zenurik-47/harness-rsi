"""T1: trial retrieval over a registry snapshot or a remote search endpoint.

The real system encodes each trial question with an embedding model and ranks
by cosine similarity. The local demo uses a deterministic token index, while the
SQLite backend uses FTS5 BM25 plus a TTE emulability prior over the real
ClinicalTrials.gov v2 corpus. Both keep the same output contract: every
candidate carries its question and its arms, so the researcher can combine arms
across records into a new comparison.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..contracts import ToolError, ToolResult
from .base import Tool

TOKEN = re.compile(r"[a-z0-9]+")
_SURVIVAL_PATTERN = re.compile(
    r"\b(survival|mortality|death|recurrence|progression|os|pfs|dfs)\b",
    re.IGNORECASE,
)
_ONCOLOGY_PATTERN = re.compile(
    r"(surg|resect|mastectomy|lumpectomy|breast-conserving|radiation|"
    r"radiotherapy|chemotherap|chemo\b)",
    re.IGNORECASE,
)
_SOMATIC_TYPES = {"DRUG", "PROCEDURE", "RADIATION", "BIOLOGICAL", "DEVICE"}
_ONCOLOGY_MODALITIES = {"surgery", "mastectomy", "bcs", "radiation"}


def _tokens(text: str) -> list:
    return TOKEN.findall((text or "").lower())


def _json_list(value) -> list:
    if isinstance(value, list):
        return value
    if not value:
        return []
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def _exclude_set(values) -> set:
    if not values:
        return set()
    if isinstance(values, str):
        values = [values]
    try:
        items = list(values)
    except TypeError:
        return set()
    return {str(item).strip().lower() for item in items if str(item).strip()}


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
    if any(word in low for word in ("breast-conserving", "breast conserving",
                                    "lumpectomy", "bcs")):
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
    default_age = raw.get("min_age")
    if default_age is None:
        default_age = 65 if "65" in question else 40
    for offset, arm in enumerate(arms):
        arm.setdefault("id", f"{index}{chr(97 + offset)}")
        arm.setdefault("modality", _modality(str(arm.get("name", ""))))
        arm.setdefault("age_floor", default_age)
    result = {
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
    for key in ("arm_count", "intervention_types", "enrollment", "primary_outcome",
                "study_type", "phases", "min_age", "why"):
        if key in raw:
            result[key] = raw[key]
    if "arm_count" not in result:
        result["arm_count"] = len(arms)
    if "intervention_types" not in result:
        result["intervention_types"] = []
    return result


def _seer_oncology_match(primary_outcome: str, summary: str, arms: list,
                         intervention_types) -> bool:
    text = f"{primary_outcome} {summary}"
    if _SURVIVAL_PATTERN.search(text):
        return True
    if _ONCOLOGY_PATTERN.search(text):
        return True
    for arm in arms or []:
        if not isinstance(arm, dict):
            continue
        modality = str(arm.get("modality") or "").lower()
        if modality in _ONCOLOGY_MODALITIES:
            return True
        if _ONCOLOGY_PATTERN.search(str(arm.get("name") or "")):
            return True
    types = {str(t).upper() for t in (intervention_types or []) if str(t).strip()}
    return bool(types & {"RADIATION", "SURGERY"})


class TrialSearch(Tool):
    name = "T1"

    def __init__(self, trials_path: str = None, backend=None, endpoint: str = "",
                 timeout_s: int = 30, api_key_env: str = "TTE_API_KEY",
                 dataset: str = ""):
        super().__init__(backend)
        root = Path(__file__).resolve().parents[2]
        default_json = root / "knowledge" / "trials.json"
        if trials_path:
            path = Path(trials_path)
            if not path.is_absolute() and not path.exists():
                candidate = root / path
                if candidate.exists():
                    path = candidate
        else:
            path = default_json
        if path.suffix.lower() in (".sqlite", ".db", ".sqlite3") and not path.exists():
            if default_json.exists():
                path = default_json
        self.trials_path = path
        self.is_sqlite = path.suffix.lower() in (".sqlite", ".db", ".sqlite3")
        self.trials = []
        if not self.is_sqlite:
            self.trials = json.loads(path.read_text(encoding="utf-8")).get("trials", [])
        self.endpoint = (endpoint or "").strip()
        self.timeout_s = int(timeout_s)
        self.api_key_env = api_key_env
        self.dataset = str(dataset or "")

    def run(self, payload: dict, ctx) -> ToolResult:
        payload = payload or {}
        disease = str(payload.get("disease", "") or "")
        treatments = payload.get("treatments") or []
        top_k = int(payload.get("top_k", 3) or 3)
        exclude = payload.get("exclude_nct_ids")
        dataset = payload.get("dataset")
        if not dataset and ctx is not None:
            data_dict = getattr(ctx, "data_dict", None)
            if isinstance(data_dict, dict):
                dataset = data_dict.get("dataset")
        if not dataset:
            dataset = self.dataset
        if self.endpoint:
            return self._remote(disease, top_k)
        if self.is_sqlite:
            return self._local_sqlite(
                disease, treatments, top_k,
                exclude_nct_ids=exclude, dataset=dataset,
            )
        return self._local(disease, treatments, top_k, exclude_nct_ids=exclude)

    # ------------------------------------------------------------- JSON local
    def _local(self, disease: str, treatments: list, top_k: int,
               exclude_nct_ids=None) -> ToolResult:
        start = time.perf_counter()
        excluded = _exclude_set(exclude_nct_ids)
        query = " ".join([disease] + list(treatments or []))
        wanted = set(_tokens(query))
        scored = []
        for trial in self.trials:
            nct = str(trial.get("nct_id") or "").strip().lower()
            if nct and nct in excluded:
                continue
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

    # ------------------------------------------------------------ SQLite FTS5
    @staticmethod
    def _fts_expression(query: str) -> tuple:
        tokens = []
        for token in _tokens(query):
            if token not in tokens:
                tokens.append(token)
        tokens = tokens[:40]
        expression = " OR ".join(f'"{token}"' for token in tokens)
        return expression, tokens

    def _local_sqlite(self, disease: str, treatments: list, top_k: int,
                      exclude_nct_ids=None, dataset=None) -> ToolResult:
        start = time.perf_counter()
        query = " ".join(
            [str(disease or "")] + [str(item) for item in (treatments or [])]
        ).strip()
        fts_expression, tokens = self._fts_expression(query)
        if not tokens:
            latency_ms = int((time.perf_counter() - start) * 1000)
            return ToolResult(
                tool="T1",
                output={"query": query, "top_k": top_k,
                        "source": "local-ctg-sqlite", "trials": []},
                meta={"model_version": "bm25-sqlite-v1", "prompt_source": "local",
                      "prompt_hash": "", "tokens_in": 0, "tokens_out": 0,
                      "latency_ms": latency_ms, "cache_hit": False, "dict_version": ""},
            )
        excluded = _exclude_set(exclude_nct_ids)
        candidate_limit = max(int(top_k) * 10, 50) + len(excluded)
        sql = (
            "SELECT trials.nct_id, trials.title, trials.summary, "
            "trials.conditions_json, trials.interventions_json, trials.arms_json, "
            "trials.arm_count, trials.intervention_types_json, trials.phases_json, "
            "trials.enrollment, trials.min_age, trials.primary_outcome, "
            "trials.study_type, "
            "bm25(trials_fts, 3.0, 2.5, 2.0, 1.0, 1.5) AS bm25_raw "
            "FROM trials_fts JOIN trials ON trials.nct_id = trials_fts.nct_id "
            "WHERE trials_fts MATCH ?"
        )
        params = [fts_expression]
        if excluded:
            ordered_excluded = sorted(excluded)
            placeholders = ",".join("?" for _ in ordered_excluded)
            sql += f" AND LOWER(trials.nct_id) NOT IN ({placeholders})"
            params.extend(ordered_excluded)
        sql += " ORDER BY bm25_raw ASC LIMIT ?"
        params.append(candidate_limit)
        try:
            conn = sqlite3.connect(str(self.trials_path))
            try:
                rows = conn.execute(sql, params).fetchall()
            finally:
                conn.close()
        except sqlite3.Error as exc:
            raise ToolError("T1.SEARCH_FAILED", f"sqlite search failed: {exc}") from exc

        seer_prior = "seer" in str(dataset or "").lower()
        scored = []
        for row in rows:
            nct_id = str(row[0] or "")
            if nct_id.strip().lower() in excluded:
                continue
            try:
                bm25_raw = float(row[13]) if row[13] is not None else 0.0
            except (TypeError, ValueError):
                bm25_raw = 0.0
            relevance = -bm25_raw
            arm_count = 0 if row[6] is None else int(row[6] or 0)
            intervention_types = {
                str(item).upper() for item in _json_list(row[7]) if str(item).strip()
            }
            enrollment = 0 if row[9] is None else int(row[9] or 0)
            min_age = 18 if row[10] is None else int(row[10])
            summary = str(row[2] or "")
            primary_outcome = str(row[11] or "")
            arms = _json_list(row[5])
            bonus = 0.0
            reasons = [f"bm25={relevance:.2f}"]
            if arm_count >= 2:
                bonus += 2.5
                reasons.append("arm_count>=2 +2.5")
            else:
                bonus -= 2.0
                reasons.append("arm_count<2 -2.0")
            if intervention_types & _SOMATIC_TYPES:
                bonus += 1.8
                reasons.append("somatic +1.8")
            elif intervention_types and intervention_types <= {"BEHAVIORAL", "OTHER"}:
                bonus -= 1.2
                reasons.append("behavioral/other -1.2")
            if enrollment >= 100:
                bonus += 0.8
                reasons.append("enrollment>=100 +0.8")
            if seer_prior and _seer_oncology_match(
                    primary_outcome, summary, arms, intervention_types):
                bonus += 1.5
                reasons.append("seer-oncology +1.5")
            score = relevance + bonus
            scored.append({
                "nct_id": nct_id,
                "title": str(row[1] or ""),
                "question": summary or str(row[1] or ""),
                "summary": summary,
                "conditions": _json_list(row[3]),
                "interventions": _json_list(row[4]),
                "arms": arms,
                "arm_count": arm_count,
                "intervention_types": sorted(intervention_types),
                "enrollment": enrollment,
                "min_age": min_age,
                "primary_outcome": primary_outcome,
                "study_type": str(row[12] or ""),
                "phases": _json_list(row[8]),
                "score": round(score, 4),
                "why": "BM25 + TTE emulability reranking (" + "; ".join(reasons) + ")",
            })
        scored.sort(key=lambda item: (-item["score"], item["nct_id"]))
        hits = [
            _normalise_trial(item, rank)
            for rank, item in enumerate(scored[:max(0, int(top_k))], 1)
        ]
        latency_ms = int((time.perf_counter() - start) * 1000)
        return ToolResult(
            tool="T1",
            output={"query": query, "top_k": top_k,
                    "source": "local-ctg-sqlite", "trials": hits},
            meta={"model_version": "bm25-sqlite-v1", "prompt_source": "local",
                  "prompt_hash": "", "tokens_in": len(tokens), "tokens_out": 0,
                  "latency_ms": latency_ms, "cache_hit": False, "dict_version": ""},
        )

    # ---------------------------------------------------------------- remote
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
