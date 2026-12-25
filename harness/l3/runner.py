"""L3 cross-generation harness evolution runner.

Implements fixed-denominator task scoring (16 assertions, skip = 0),
tiered progression score S(x) in {0,1,2,3}, paired zero-regression holdout
gating, selftest admission, archive and human-readable evolution report.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from ..backends.base import BackendError
from ..contracts import ToolError
from ..demo import ROOT, build_backend, build_controller, resolve_trials_path
from ..dict.model import load_dictionary
from ..layers.task_spec import TaskSpec
from .freeze import compute_freeze_manifest, verify_freeze_manifest
from .patch import (apply_patch_to_state, default_state, validate_patch,
                    word_ngrams, holdout_ngrams, MAX_PROMPT_SLOT_CHARS)
from .proposer import build_failure_digest, propose_candidates

TOTAL_ASSERTIONS = 16
SPLIT_NAMES = ("selftest", "dev", "holdout")


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _normalize_finding(finding) -> dict:
    if isinstance(finding, dict):
        return finding
    where = getattr(finding, "where", None) or {}
    return {
        "assertion": getattr(finding, "assertion", ""),
        "status": getattr(finding, "status", ""),
        "code": getattr(finding, "code", ""),
        "message": getattr(finding, "message", ""),
        "where": where if isinstance(where, dict) else {},
    }


def _findings_for(episode, target: str) -> list:
    verdicts = _get(episode, "verdicts", None)
    if not isinstance(verdicts, dict):
        return []
    verdict = verdicts.get(target)
    if verdict is None:
        return []
    if hasattr(verdict, "findings"):
        raw = verdict.findings
    elif isinstance(verdict, dict):
        raw = verdict.get("findings") or []
    else:
        raw = []
    return [_normalize_finding(item) for item in (raw or [])]


def _status_of(findings: list, assertion: str) -> str:
    for finding in findings:
        if str(finding.get("assertion") or "") == assertion:
            return str(finding.get("status") or "").lower()
    return ""


def _layer_ok(findings: list) -> bool:
    if not findings:
        return False
    statuses = [str(item.get("status") or "").lower() for item in findings]
    if any(status == "fail" for status in statuses):
        return False
    return any(status == "pass" for status in statuses)


def _result_tokens(results) -> tuple:
    tokens_in = 0
    tokens_out = 0
    if isinstance(results, dict):
        for entry in results.values():
            if not isinstance(entry, dict):
                continue
            meta = entry.get("meta")
            if not isinstance(meta, dict):
                continue
            tokens_in += int(meta.get("tokens_in") or 0)
            tokens_out += int(meta.get("tokens_out") or 0)
    return tokens_in, tokens_out, tokens_in + tokens_out


def score_episode(episode) -> dict:
    """Score one episode with the fixed 16-assertion denominator and S(x)."""
    raw_verdicts = _get(episode, "verdicts", None)
    direct_hard = _get(episode, "hard_pass", None) if not raw_verdicts else None
    if direct_hard is not None:
        hard_pass = _to_int01(direct_hard)
        tier_score = _to_int(_get(episode, "tier_score", 0), 0)
        pass_count = _to_int(_get(episode, "pass_count", 0), 0)
        fail_count = _to_int(
            _get(episode, "fail_count", max(0, TOTAL_ASSERTIONS - pass_count)), 0)
        v0_pass = bool(_get(episode, "v0_pass",
                            hard_pass == 1 or tier_score >= 1))
        v1_pass = bool(_get(episode, "v1_pass",
                            hard_pass == 1 or tier_score >= 2))
        v2_pass = bool(_get(episode, "v2_pass",
                            hard_pass == 1 or tier_score >= 3))
        report = _get(episode, "report", {}) or {}
        if not isinstance(report, dict):
            report = {}
        repairs = _to_int(
            _get(episode, "repairs", report.get("repairs", 0)), 0)
        zero_repair = _to_int(
            _get(episode, "zero_repair",
                1 if hard_pass == 1 and repairs == 0 else 0), 0)
        total_tokens = _to_int(_get(episode, "total_tokens", 0), 0)
        tokens_in = _to_int(_get(episode, "tokens_in", 0), 0)
        tokens_out = _to_int(_get(episode, "tokens_out", 0), 0)
        task = _get(episode, "task", {}) or {}
        task_id = str(
            _get(episode, "task_id", "")
            or (task.get("task_id") if isinstance(task, dict) else "")
            or report.get("task_id") or "")
        failure_codes = [
            str(code) for code in (_get(episode, "failure_codes", []) or [])
        ]
        return {
            "episode_id": str(
                _get(episode, "id", "") or _get(episode, "episode_id", "") or ""),
            "task_id": task_id,
            "v0_pass": v0_pass,
            "v1_pass": v1_pass,
            "v2_pass": v2_pass,
            "hard_pass": hard_pass,
            "tier_score": tier_score,
            "tier": tier_score,
            "S": tier_score,
            "pass_count": pass_count,
            "fixed_pass_count": pass_count,
            "total_assertions": TOTAL_ASSERTIONS,
            "fail_count": fail_count,
            "v0_crashes": _to_int(
                _get(episode, "v0_crashes", 0 if v0_pass else 1), 0),
            "repairs": repairs,
            "zero_repair": zero_repair,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "total_tokens": total_tokens,
            "failure_codes": sorted(set(failure_codes)),
        }
    v0 = _findings_for(episode, "V0")
    v1 = _findings_for(episode, "V1")
    v2 = _findings_for(episode, "V2")
    v0_pass = _layer_ok(v0)
    v1_pass = _layer_ok(v1)
    v2_has_fail = any(str(f.get("status") or "").lower() == "fail" for f in v2)
    v2_pass = (
        bool(v2)
        and not v2_has_fail
        and _status_of(v2, "EXEC.SUCCESS") == "pass"
        and _status_of(v2, "COHORT.NONEMPTY") == "pass"
    )
    hard_pass = 1 if (v0_pass and v1_pass and v2_pass) else 0
    tier_score = (
        int(v0_pass)
        + int(v0_pass and v1_pass)
        + int(v0_pass and v1_pass and v2_pass)
    )
    all_findings = v0 + v1 + v2
    pass_count = sum(
        1 for finding in all_findings
        if str(finding.get("status") or "").lower() == "pass"
    )
    fail_count = sum(
        1 for finding in all_findings
        if str(finding.get("status") or "").lower() == "fail"
    )

    report = _get(episode, "report", {}) or {}
    if not isinstance(report, dict):
        report = {}
    l1_rounds = _get(episode, "l1_rounds", []) or []
    if "repairs" in report:
        try:
            repairs = int(report.get("repairs") or 0)
        except (TypeError, ValueError):
            repairs = 0
    else:
        repairs = len([
            item for item in l1_rounds
            if isinstance(item, dict) and "patches" in item
        ])
    zero_repair = 1 if (hard_pass == 1 and repairs == 0) else 0

    token_usage = report.get("token_usage")
    tokens_in = tokens_out = total_tokens = 0
    if isinstance(token_usage, dict) and "total" in token_usage:
        try:
            total_tokens = int(token_usage.get("total") or 0)
            tokens_in = int(token_usage.get("tokens_in") or 0)
            tokens_out = int(token_usage.get("tokens_out") or 0)
        except (TypeError, ValueError):
            total_tokens = 0
    if not total_tokens:
        tokens_in, tokens_out, total_tokens = _result_tokens(
            _get(episode, "results", {}))

    failure_codes = set()
    for finding in all_findings:
        if str(finding.get("status") or "").lower() != "fail":
            continue
        code = str(finding.get("code") or finding.get("assertion") or "")
        if code:
            failure_codes.add(code)
        where = finding.get("where")
        if isinstance(where, dict):
            for sub in where.get("sub_errors") or []:
                if isinstance(sub, dict) and sub.get("code"):
                    failure_codes.add(str(sub["code"]))

    task = _get(episode, "task", {}) or {}
    task_id = str(
        (task.get("task_id") if isinstance(task, dict) else "")
        or report.get("task_id") or _get(episode, "task_id") or ""
    )
    episode_id = str(
        _get(episode, "id", "") or _get(episode, "episode_id", "") or ""
    )
    v0_crashes = 0 if v0_pass else 1
    return {
        "episode_id": episode_id,
        "task_id": task_id,
        "v0_pass": bool(v0_pass),
        "v1_pass": bool(v1_pass),
        "v2_pass": bool(v2_pass),
        "hard_pass": hard_pass,
        "tier_score": tier_score,
        "pass_count": pass_count,
        "fixed_pass_count": pass_count,
        "total_assertions": TOTAL_ASSERTIONS,
        "fail_count": fail_count,
        "v0_crashes": v0_crashes,
        "repairs": repairs,
        "zero_repair": zero_repair,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "total_tokens": total_tokens,
        "failure_codes": sorted(failure_codes),
    }


# ---------------------------------------------------------------- promotion
def _to_int01(value) -> int:
    if isinstance(value, str):
        return 1 if value.strip().lower() in (
            "1", "true", "yes", "pass", "passed") else 0
    return 1 if value else 0


def _to_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_task_score(item, index: int = 0) -> dict:
    if not isinstance(item, dict):
        item = {
            "hard_pass": _get(item, "hard_pass", 0),
            "tier_score": _get(item, "tier_score", 0),
            "pass_count": _get(item, "pass_count", 0),
            "total_tokens": _get(item, "total_tokens", 0),
            "repairs": _get(item, "repairs", 0),
            "task_id": _get(item, "task_id", ""),
        }
    task_id = str(
        item.get("task_id") or item.get("id")
        or (item.get("task") or {}).get("task_id")
        or f"__idx_{index}"
    )
    v0_pass = item.get("v0_pass")
    v1_pass = item.get("v1_pass")
    v2_pass = item.get("v2_pass")
    if "hard_pass" in item:
        hard_pass = _to_int01(item.get("hard_pass"))
    elif v0_pass is not None and v1_pass is not None and v2_pass is not None:
        hard_pass = 1 if (v0_pass and v1_pass and v2_pass) else 0
    else:
        hard_pass = 0
    if "tier_score" in item:
        tier_score = _to_int(item.get("tier_score"), 0)
    elif "tier" in item:
        tier_score = _to_int(item.get("tier"), 0)
    elif "S" in item:
        tier_score = _to_int(item.get("S"), 0)
    elif v0_pass is not None:
        tier_score = (
            int(bool(v0_pass))
            + int(bool(v0_pass) and bool(v1_pass))
            + int(bool(v0_pass) and bool(v1_pass) and bool(v2_pass))
        )
    else:
        tier_score = 0
    pass_count = _to_int(
        item.get("pass_count", item.get("fixed_pass_count", 0)), 0)
    repairs = _to_int(
        item.get("repairs", item.get("l1_repairs", 0)), 0)
    if "zero_repair" in item:
        zero_repair = _to_int(item.get("zero_repair"), 0)
    elif "repairs" in item or "l1_repairs" in item:
        zero_repair = 1 if (hard_pass == 1 and repairs == 0) else 0
    else:
        zero_repair = 0
    if "total_tokens" in item:
        total_tokens = _to_int(item.get("total_tokens"), 0)
    elif "tokens_total" in item:
        total_tokens = _to_int(item.get("tokens_total"), 0)
    else:
        total_tokens = 0
    if "v0_crashes" in item:
        v0_crashes = _to_int(item.get("v0_crashes"), 0)
    elif "v0_crash" in item:
        v0_crashes = _to_int(item.get("v0_crash"), 0)
    elif v0_pass is not None:
        v0_crashes = 0 if v0_pass else 1
    else:
        v0_crashes = 0
    return {
        "task_id": task_id,
        "hard_pass": hard_pass,
        "tier_score": tier_score,
        "tier": tier_score,
        "S": tier_score,
        "pass_count": pass_count,
        "repairs": repairs,
        "zero_repair": zero_repair,
        "total_tokens": total_tokens,
        "v0_crashes": v0_crashes,
    }


def _normalize_split(value) -> tuple:
    """Return (task_list, aggregate_dict) from a list or summary mapping."""
    tasks = []
    explicit = {}
    if isinstance(value, (list, tuple)):
        tasks = [
            _normalize_task_score(item, index)
            for index, item in enumerate(value)
        ]
    elif isinstance(value, dict):
        list_key = None
        for key in ("tasks", "scores", "episodes", "results"):
            if isinstance(value.get(key), list):
                list_key = key
                break
        if list_key:
            tasks = [
                _normalize_task_score(item, index)
                for index, item in enumerate(value.get(list_key) or [])
            ]
            explicit = value
        else:
            looks_mapping = bool(value) and all(
                isinstance(item, dict) for item in value.values()
            )
            if looks_mapping and not any(
                    key in value for key in (
                        "hard_pass", "v0_crashes", "total_count",
                        "tier_score_sum", "pass_count_sum")):
                for key, item in value.items():
                    task_item = dict(item)
                    task_item.setdefault("task_id", str(key))
                    tasks.append(_normalize_task_score(task_item))
            else:
                explicit = value
    elif value is not None:
        tasks = [_normalize_task_score(value)]
    count = len(tasks)
    repairs_sum = sum(task["repairs"] for task in tasks)
    aggregate = {
        "total_count": count,
        "hard_pass": sum(task["hard_pass"] for task in tasks),
        "v0_crashes": sum(task["v0_crashes"] for task in tasks),
        "tier_score_sum": sum(task["tier_score"] for task in tasks),
        "pass_count_sum": sum(task["pass_count"] for task in tasks),
        "zero_repair": sum(task["zero_repair"] for task in tasks),
        "repairs_sum": repairs_sum,
        "avg_repairs": (repairs_sum / count if count else 0.0),
        "total_tokens": sum(task["total_tokens"] for task in tasks),
    }
    if not tasks and isinstance(explicit, dict):
        aliases = {
            "hard_pass": ("hard_pass", "hard_pass_count"),
            "v0_crashes": ("v0_crashes", "v0_crash_count"),
            "total_count": ("total_count",),
            "tier_score_sum": ("tier_score_sum", "sum_tier_score"),
            "pass_count_sum": ("pass_count_sum", "sum_pass_count"),
            "zero_repair": ("zero_repair",),
            "avg_repairs": ("avg_repairs",),
            "total_tokens": ("total_tokens",),
        }
        for canonical, keys in aliases.items():
            for key in keys:
                if key in explicit:
                    aggregate[canonical] = explicit[key]
                    break
    return tasks, aggregate


def _paired_metrics(parent_value, child_value, split: str) -> dict:
    parent_tasks, parent_agg = _normalize_split(parent_value)
    child_tasks, child_agg = _normalize_split(child_value)
    parent_map = {}
    for index, task in enumerate(parent_tasks):
        parent_map.setdefault(task["task_id"] or f"__idx_{index}", task)
    child_map = {}
    for index, task in enumerate(child_tasks):
        child_map.setdefault(task["task_id"] or f"__idx_{index}", task)
    keys = [key for key in parent_map if key in child_map]
    if keys:
        n10 = sum(
            1 for key in keys
            if parent_map[key]["hard_pass"] == 1
            and child_map[key]["hard_pass"] == 0
        )
        n01 = sum(
            1 for key in keys
            if parent_map[key]["hard_pass"] == 0
            and child_map[key]["hard_pass"] == 1
        )
        parent_tier = sum(parent_map[key]["tier_score"] for key in keys)
        child_tier = sum(child_map[key]["tier_score"] for key in keys)
        parent_pass = sum(parent_map[key]["pass_count"] for key in keys)
        child_pass = sum(child_map[key]["pass_count"] for key in keys)
        parent_zero = sum(parent_map[key]["zero_repair"] for key in keys)
        child_zero = sum(child_map[key]["zero_repair"] for key in keys)
        parent_repairs = sum(parent_map[key]["repairs"] for key in keys)
        child_repairs = sum(child_map[key]["repairs"] for key in keys)
        parent_tokens = sum(parent_map[key]["total_tokens"] for key in keys)
        child_tokens = sum(child_map[key]["total_tokens"] for key in keys)
        count = len(keys)
        parent_avg = parent_repairs / count if count else 0.0
        child_avg = child_repairs / count if count else 0.0
    else:
        # Summary-only fallback for callers that pass aggregate dicts.
        n10 = _to_int(
            child_value.get("n10", child_value.get("n10_" + split))
            if isinstance(child_value, dict) else None,
            _to_int(
                parent_value.get("n10", parent_value.get("n10_" + split))
                if isinstance(parent_value, dict) else 0, 0),
        )
        n01 = _to_int(
            child_value.get("n01", child_value.get("n01_" + split))
            if isinstance(child_value, dict) else None,
            _to_int(
                parent_value.get("n01", parent_value.get("n01_" + split))
                if isinstance(parent_value, dict) else 0, 0),
        )
        parent_tier = _to_int(parent_agg.get("tier_score_sum"), 0)
        child_tier = _to_int(child_agg.get("tier_score_sum"), 0)
        parent_pass = _to_int(parent_agg.get("pass_count_sum"), 0)
        child_pass = _to_int(child_agg.get("pass_count_sum"), 0)
        parent_zero = _to_int(parent_agg.get("zero_repair"), 0)
        child_zero = _to_int(child_agg.get("zero_repair"), 0)
        parent_tokens = _to_int(parent_agg.get("total_tokens"), 0)
        child_tokens = _to_int(child_agg.get("total_tokens"), 0)
        parent_avg = float(parent_agg.get("avg_repairs") or 0.0)
        child_avg = float(child_agg.get("avg_repairs") or 0.0)
        count = len(keys)
    return {
        "aligned_count": count,
        "complete": count > 0 and count == len(parent_tasks) == len(child_tasks),
        "n10": n10,
        "n01": n01,
        "net_hard": n01 - n10,
        "parent_tier_sum": parent_tier,
        "child_tier_sum": child_tier,
        "delta_tier": child_tier - parent_tier,
        "parent_pass_sum": parent_pass,
        "child_pass_sum": child_pass,
        "delta_pass": child_pass - parent_pass,
        "parent_zero_repair": parent_zero,
        "child_zero_repair": child_zero,
        "delta_zero_repair": child_zero - parent_zero,
        "parent_avg_repairs": parent_avg,
        "child_avg_repairs": child_avg,
        "parent_total_tokens": parent_tokens,
        "child_total_tokens": child_tokens,
        "parent_aggregate": parent_agg,
        "child_aggregate": child_agg,
    }


def _make_decision(promoted: bool, code: str, detail: str,
                   metrics: dict) -> dict:
    decision = "PROMOTE" if promoted else code
    return {
        "promoted": bool(promoted),
        "accepted": bool(promoted),
        "decision": decision,
        "status": decision,
        "reject_code": "" if promoted else code,
        "reason": decision,
        "detail": detail,
        "metrics": dict(metrics),
        **metrics,
    }


def decide_promotion(parent_selftest, child_selftest,
                     parent_dev, child_dev,
                     parent_hold, child_hold) -> dict:
    """Apply selftest gate, paired holdout zero-regression and dev net gain."""
    _pt_self, parent_self = _normalize_split(parent_selftest)
    _ct_self, child_self = _normalize_split(child_selftest)
    parent_self_hp = _to_int(parent_self.get("hard_pass"), 0)
    child_self_hp = _to_int(child_self.get("hard_pass"), 0)
    child_self_v0 = _to_int(child_self.get("v0_crashes"), 0)
    hold = _paired_metrics(parent_hold, child_hold, "hold")
    dev = _paired_metrics(parent_dev, child_dev, "dev")
    metrics = {
        "selftest_parent_hard_pass": parent_self_hp,
        "selftest_child_hard_pass": child_self_hp,
        "selftest_child_v0_crashes": child_self_v0,
        "n10_hold": hold["n10"],
        "n01_hold": hold["n01"],
        "aligned_hold": hold["aligned_count"],
        "holdout_len": hold["aligned_count"],
        "delta_tier_hold": hold["delta_tier"],
        "delta_pass_hold": hold["delta_pass"],
        "n10_dev": dev["n10"],
        "n01_dev": dev["n01"],
        "aligned_dev": dev["aligned_count"],
        "net_hard_dev": dev["net_hard"],
        "delta_tier_dev": dev["delta_tier"],
        "delta_pass_dev": dev["delta_pass"],
        "delta_zero_repair": dev["delta_zero_repair"],
        "avg_repairs_parent_dev": dev["parent_avg_repairs"],
        "avg_repairs_child_dev": dev["child_avg_repairs"],
        "total_tokens_parent_dev": dev["parent_total_tokens"],
        "total_tokens_child_dev": dev["child_total_tokens"],
    }
    self_ids = {row["task_id"] for row in _pt_self}
    if (not self_ids or len(self_ids) != len(_pt_self)
            or len(self_ids) != len(_ct_self)
            or self_ids != {row["task_id"] for row in _ct_self}
            or not hold["complete"] or not dev["complete"]):
        return _make_decision(False, "REJECT.UNPAIRED",
                              "each split requires complete unique task pairs", metrics)
    if not (child_self_hp >= parent_self_hp and child_self_v0 == 0):
        return _make_decision(
            False, "REJECT.SELFTEST",
            "selftest hard_pass dropped or child has V0 crashes", metrics)
    holdout_ok = (
        hold["n10"] == 0 if hold["aligned_count"] <= 10
        else (hold["n10"] == 0 or hold["n10"] < hold["n01"])
    )
    if not holdout_ok or hold["child_tier_sum"] < hold["parent_tier_sum"]:
        return _make_decision(
            False, "REJECT.HOLDOUT_REGRESSION",
            "paired holdout regression (n10 > 0 or tier score dropped)",
            metrics)
    net_hard = dev["net_hard"]
    delta_tier = dev["delta_tier"]
    delta_pass = dev["delta_pass"]
    delta_zero = dev["delta_zero_repair"]
    promote = False
    if net_hard > 0:
        promote = True
    elif net_hard == 0 and delta_tier >= 0:
        if delta_tier > 0 or delta_pass >= 2 or (delta_pass >= 0 and delta_zero > 0):
            promote = True
        elif (delta_tier == 0 and delta_pass >= 0
              and (dev["child_avg_repairs"] < dev["parent_avg_repairs"]
                   or dev["child_total_tokens"] < dev["parent_total_tokens"])):
            promote = True
    if promote:
        return _make_decision(True, "", "promoted on dev paired comparison", metrics)
    return _make_decision(
        False, "REJECT.NO_GAIN",
        "no paired dev gain meeting the promotion threshold", metrics)


# -------------------------------------------------------------------- runner
def _load_config(config) -> dict:
    if config is None:
        return {}
    if isinstance(config, dict):
        return copy.deepcopy(config)
    path = Path(config)
    if not path.is_absolute() and not path.exists():
        candidate = ROOT / path
        if candidate.exists():
            path = candidate
    if path.exists():
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            value = {}
        return value if isinstance(value, dict) else {}
    return {}


def _load_manifest(manifest_path):
    if isinstance(manifest_path, dict):
        return copy.deepcopy(manifest_path), None
    path = Path(manifest_path)
    if not path.is_absolute() and not path.exists():
        candidate = ROOT / path
        if candidate.exists():
            path = candidate
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, path


def _split_summary(scores: list) -> dict:
    count = len(scores or [])
    tiers = sum(int(item.get("tier_score", 0) or 0) for item in scores or [])
    hard = sum(int(item.get("hard_pass", 0) or 0) for item in scores or [])
    passes = sum(int(item.get("pass_count", 0) or 0) for item in scores or [])
    crashes = sum(int(item.get("v0_crashes", 0) or 0) for item in scores or [])
    repairs = sum(int(item.get("repairs", 0) or 0) for item in scores or [])
    tokens = sum(int(item.get("total_tokens", 0) or 0) for item in scores or [])
    return {
        "total_count": count,
        "hard_pass": hard,
        "v0_crashes": crashes,
        "tier_score_sum": tiers,
        "avg_tier_score": round(tiers / count, 4) if count else 0.0,
        "pass_count_sum": passes,
        "zero_repair": sum(int(item.get("zero_repair", 0) or 0)
                           for item in scores or []),
        "repairs_sum": repairs,
        "avg_repairs": (repairs / count if count else 0.0),
        "total_tokens": tokens,
    }


def _safe_name(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or ""))
    return text.strip("._") or "item"


def _sanitize_candidate_id(value, gen: int, index: int) -> str:
    text = _safe_name(value or f"gen{gen}_cand{index}")
    return text[:80] or f"gen{gen}_cand{index}"


def _write_report(path: Path, archive: dict) -> None:
    lines = [
        "# L3 Cross-Generation Evolution Report",
        "",
        f"- Created: {archive.get('created_at', '')}",
        f"- Backend: {archive.get('backend', '')}",
        f"- Generations: {archive.get('generations', 0)}",
        f"- Candidates per generation: {archive.get('n_candidates', 0)}",
        f"- Freeze manifest SHA-256: "
        f"{(archive.get('freeze_manifest') or {}).get('manifest_sha256', '')}",
        "- Split sizes: " + ", ".join(
            f"{name}={archive.get('split_sizes', {}).get(name, 0)}"
            for name in SPLIT_NAMES
        ),
        "",
        "## Baseline H0",
        "",
        "| split | hard_pass | tier_sum | pass_sum | v0_crashes | avg_tier |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    baseline = archive.get("baseline") or {}
    for name in SPLIT_NAMES:
        item = baseline.get(name) or {}
        lines.append(
            f"| {name} | {item.get('hard_pass', 0)} | "
            f"{item.get('tier_score_sum', 0)} | "
            f"{item.get('pass_count_sum', 0)} | "
            f"{item.get('v0_crashes', 0)} | "
            f"{item.get('avg_tier_score', 0.0)} |"
        )
    lines += [
        "",
        "## Candidate Archive",
        "",
        "| gen | candidate_id | decision | selftest_hp | hold_n10 | hold_n01 | "
        "dev_net_hard | delta_tier | delta_pass | delta_zero_repair |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in archive.get("archive") or []:
        metrics = entry.get("metrics") or {}
        lines.append(
            f"| {entry.get('generation', '')} | {entry.get('candidate_id', '')} | "
            f"{entry.get('decision', '')} | "
            f"{metrics.get('selftest_child_hard_pass', '')} | "
            f"{metrics.get('n10_hold', '')} | "
            f"{metrics.get('n01_hold', '')} | "
            f"{metrics.get('net_hard_dev', '')} | "
            f"{metrics.get('delta_tier_dev', '')} | "
            f"{metrics.get('delta_pass_dev', '')} | "
            f"{metrics.get('delta_zero_repair', '')} |"
        )
    lines += [
        "",
        "## Promoted Lineage",
        "",
    ]
    lineage = archive.get("lineage") or []
    if lineage:
        for item in lineage:
            lines.append(
                f"- gen {item.get('generation')}: {item.get('candidate_id')} "
                f"— {item.get('decision', 'PROMOTE')}"
            )
    else:
        lines.append("- (no candidate promoted; H0 retained)")

    lines += [
        "",
        "## Final Promoted State",
        "",
        "```json",
        json.dumps(archive.get("final_state") or {}, ensure_ascii=False, indent=2),
        "```",
        "",
        "Every candidate (promoted or rejected) is archived with paired metrics "
        "and validation outcome.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _rejection_feedback(entry):
    feedback = {key: entry[key] for key in ("generation", "candidate_id", "decision", "detail")}
    feedback["detail"] = str(feedback["detail"])[:160]
    ops = entry["patch"].get("ops")
    summaries = []
    if isinstance(ops, list) and entry["decision"] != "REJECT.LEAKAGE":
        for op in ops[:3]:
            if isinstance(op, dict):
                summaries.append(" ".join(str(op.get(k, ""))[:80]
                                          for k in ("target", "path", "op", "value")))
    feedback["ops_summary"] = summaries
    return feedback


def run_l3(manifest_path, config=None, out_dir: str = ".tmp/l3",
           generations: int = 1, candidates: int = 2,
           backend_name: str = None, backend=None,
           proposer_backend=None, allow_mock: bool = False,
           **kwargs) -> dict:
    """Run the full L3 evolution loop and write archive + report."""
    if manifest_path is None and "manifest" in kwargs:
        manifest_path = kwargs.get("manifest")
    if config is None and "config_path" in kwargs:
        config = kwargs.get("config_path")
    if "n_generations" in kwargs and generations == 1:
        generations = kwargs.get("n_generations")
    if "n_candidates" in kwargs and candidates == 2:
        candidates = kwargs.get("n_candidates")
    if "out" in kwargs and out_dir == ".tmp/l3":
        out_dir = kwargs.get("out")
    if proposer_backend is None and "proposer" in kwargs:
        proposer_backend = kwargs.get("proposer")
    if manifest_path is None:
        raise ValueError("run_l3 requires manifest_path")

    config = _load_config(config)
    manifest, manifest_file = _load_manifest(manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError("invalid split manifest")
    if "manifest_sha256" in manifest:
        payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        if hashlib.sha256(canonical.encode()).hexdigest() != manifest["manifest_sha256"]:
            raise ValueError("FREEZE.TAMPERED: split manifest checksum mismatch")
    splits = manifest.get("splits")
    if not isinstance(splits, dict):
        raise ValueError("split manifest has no splits mapping")
    tasks_by_split = {
        name: list(splits.get(name) or []) for name in SPLIT_NAMES
    }
    seen_ids, seen_questions, seen_sources = set(), set(), set()
    for name, tasks in tasks_by_split.items():
        if not tasks or len(tasks) != manifest.get("per_split", len(tasks)):
            raise ValueError(f"invalid split size: {name}")
        for index, task in enumerate(tasks):
            if not isinstance(task, dict) or task.get("split", name) != name:
                raise ValueError(f"invalid task in {name}")
            tid = str(task.get("task_id") or f"{name}_{index + 1}")
            question = " ".join(str(task.get("question") or "").casefold().split())
            source = task.get("source_index")
            if (tid in seen_ids or (question and question in seen_questions)
                    or (source is not None and source in seen_sources)):
                raise ValueError(f"duplicate task, question or source in {name}")
            seen_ids.add(tid)
            seen_questions.add(question)
            seen_sources.add(source)
    generations = max(1, int(generations))
    candidates = max(1, int(candidates))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config_backend = str(config.get("backend") or "")
    if backend_name is None:
        if backend is not None:
            backend_name = str(getattr(backend, "name", "") or "mock")
        else:
            backend_name = config_backend or "http"
    backend_name = str(backend_name or "")
    if backend_name == "scripted" and not allow_mock:
        raise ValueError(
            "L3 evolution does not allow backend_name='scripted'; "
            "use a real backend or pass allow_mock=True for unit tests")
    if backend is None:
        sequences = kwargs.get("sequences")
        backend = build_backend(config, backend_name, sequences)
    if proposer_backend is None:
        proposer_backend = backend

    trials = resolve_trials_path(config, backend_name)
    configured = (config.get("search") or {}).get("trials_path")
    if (backend_name == "http" and configured and not (config.get("search") or {}).get("endpoint")
            and not Path(configured).exists() and not (ROOT / configured).exists()):
        raise FileNotFoundError(configured)
    dict_path = (config.get("dict") or {}).get("path", "knowledge/seer_vars.json")
    target = Path(dict_path)
    if not target.is_absolute() and not target.exists():
        target = ROOT / target
    lock_args = dict(manifest_path=manifest_file, extra_files=[target, trials])
    freeze_manifest = compute_freeze_manifest(ROOT, **lock_args)
    if manifest_file and _load_manifest(manifest_file)[0] != manifest:
        raise RuntimeError("FREEZE.TAMPERED: split changed during startup")

    def _assert_freeze():
        ok, bad = verify_freeze_manifest(
            ROOT, freeze_manifest, **lock_args)
        if not ok:
            raise RuntimeError(
                "FREEZE.TAMPERED: frozen files changed: " + ", ".join(bad))
    _assert_freeze()

    # Frozen dictionary and dynamic cohort data dict (never golden answers).
    dictionary = load_dictionary(str(target))
    base_data_dict_path = ROOT / "knowledge" / "data_dict.json"
    base_data = (
        json.loads(base_data_dict_path.read_text(encoding="utf-8"))
        if base_data_dict_path.exists() else {}
    )
    data_dict = {**base_data, "expected_eligible": None, "dynamic_cohort": True}

    parent_state = default_state()
    params = parent_state.setdefault("params", {})
    dict_cfg = config.get("dict") or {}
    verifier_cfg = config.get("verifier") or {}
    params["budget_tokens"] = int(
        dict_cfg.get("budget_tokens", params.get("budget_tokens", 1500)))
    params["max_l1_rounds"] = int(
        verifier_cfg.get("max_l1_rounds", params.get("max_l1_rounds", 3)))
    params["max_patches"] = int(
        verifier_cfg.get("max_patches", params.get("max_patches", 3)))
    params["inject_episodic_hints"] = bool(
        verifier_cfg.get("inject_episodic_hints",
                         params.get("inject_episodic_hints", True)))
    initial_state = copy.deepcopy(parent_state)
    parent_lineage_id = "H0"

    run_dir = tempfile.mkdtemp(prefix="episodes_", dir=out_dir)
    def _evaluate_state(state: dict, split_name: str, eval_label: str):
        _assert_freeze()
        episodes = []
        scores = []
        for index, task in enumerate(tasks_by_split.get(split_name) or []):
            if not isinstance(task, dict):
                continue
            task_dict = dict(task)
            task_id = str(
                task_dict.get("task_id") or f"{split_name}_{index + 1}")
            task_dict["task_id"] = task_id
            task_spec = TaskSpec.from_dict(task_dict)
            eval_dir = os.path.join(
                run_dir, _safe_name(eval_label)[:60], split_name,
                f"{index}_{_safe_name(task_id)[:48]}")
            controller = build_controller(
                task_spec, sequences=None, config=config,
                out_dir=eval_dir, backend_name=backend_name,
                on_step=None, dictionary=dictionary,
                data_dict=copy.deepcopy(data_dict), l3_overrides=state,
                backend=backend,
            )
            try:
                episode = controller.run(task_spec, scenario=task_spec.scenario or "L3")
            except (ToolError, BackendError) as exc:
                if eval_label == "H0":
                    raise
                score = score_episode({"task_id": task_id, "hard_pass": 0,
                                       "failure_codes": [exc.code]})
                score.update(split=split_name, evaluation_error=exc.code)
                scores.append(score)
                continue
            if isinstance(getattr(episode, "report", None), dict):
                episode.report["split"] = split_name
                episode.report["task_id"] = task_id
            score = score_episode(episode)
            score["task_id"] = task_id
            score["split"] = split_name
            episodes.append(episode)
            scores.append(score)
        _assert_freeze()
        return episodes, scores

    parent_episodes = {}
    parent_scores = {}
    for name in SPLIT_NAMES:
        episodes, scores = _evaluate_state(parent_state, name, "H0")
        parent_episodes[name] = episodes
        parent_scores[name] = scores

    archive = {
        "version": "1.0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": backend_name,
        "episodes_dir": run_dir,
        "manifest": str(manifest_file) if manifest_file else None,
        "freeze_manifest": freeze_manifest,
        "initial_state": initial_state,
        "generations": generations,
        "n_candidates": candidates,
        "split_sizes": {
            name: len(tasks_by_split.get(name) or [])
            for name in SPLIT_NAMES
        },
        "baseline": {
            name: _split_summary(parent_scores[name]) for name in SPLIT_NAMES
        },
        "archive": [],
        "candidates": [],
        "candidate_entries": [],
        "lineage": [],
    }

    records = []
    rejected_history: list[dict] = []
    candidate_ids = {"H0"}
    for gen in range(1, generations + 1):
        # Siblings share the exact state from which their evidence was collected.
        generation_state = parent_state
        generation_parent = parent_lineage_id
        digest = build_failure_digest(
            list(parent_episodes.get("selftest") or [])
            + list(parent_episodes.get("dev") or []))
        if not digest["samples"]:
            archive["stop_reason"] = "NO_FAILURE_SAMPLES"
            break
        valid_evidence_ids = {
            sample["episode_id"]: set(sample["failure_codes"])
            for sample in digest["samples"] if sample["episode_id"]
        }
        try:
            patches = propose_candidates(
                parent_state, digest, proposer_backend,
                n_candidates=candidates, gen=gen, rejected_history=rejected_history.copy())
            proposal_error = ""
        except Exception as exc:  # keep the generation loop auditable
            patches = []
            proposal_error = f"{type(exc).__name__}: {exc}"
        if proposal_error:
            archive.setdefault("proposal_errors", []).append({
                "generation": gen, "error": proposal_error,
            })
        holdout_tasks = tasks_by_split.get("holdout") or []
        for cand_index, patch in enumerate(patches or []):
            raw_id = patch.get("candidate_id") if isinstance(patch, dict) else ""
            candidate_id = _sanitize_candidate_id(
                raw_id or f"gen{gen}_cand{cand_index + 1}",
                gen, cand_index + 1)
            if candidate_id in candidate_ids:
                candidate_id = f"gen{gen}_cand{cand_index + 1}"
                while candidate_id in candidate_ids:
                    candidate_id += "_"
            candidate_ids.add(candidate_id)
            entry = {
                "candidate_id": candidate_id,
                "generation": gen,
                "parent_candidate_id": generation_parent,
                "compared_with": parent_lineage_id,
                "patch": copy.deepcopy(patch),
            }
            ok, reject_code, detail = validate_patch(
                patch, holdout_tasks, valid_evidence_ids=valid_evidence_ids)
            if ok:
                candidate_state = apply_patch_to_state(generation_state, patch)
                protected = holdout_ngrams(holdout_tasks)
                for slot in candidate_state["prompt_slots"].values():
                    if word_ngrams(slot) & protected:
                        ok, reject_code, detail = False, "REJECT.LEAKAGE", "combined slot overlaps holdout"
                        break
                    if len(slot) > MAX_PROMPT_SLOT_CHARS:
                        ok, reject_code, detail = False, "REJECT.BAD_VALUE", "combined slot too long"
                        break
            entry["validation"] = {
                "ok": bool(ok),
                "reject_code": reject_code,
                "detail": detail,
            }
            if not ok:
                entry.update({
                    "promoted": False,
                    "accepted": False,
                    "decision": reject_code,
                    "reject_code": reject_code,
                    "reason": reject_code,
                    "detail": detail,
                    "metrics": {},
                    "paired": {},
                })
                rejected_history.append(_rejection_feedback(entry))
                records.append(entry)
                continue
            child_episodes = {}
            child_scores = {}
            for name in SPLIT_NAMES:
                episodes, scores = _evaluate_state(
                    candidate_state, name,
                    f"gen{gen}_{cand_index}_{candidate_id}")
                child_episodes[name] = episodes
                child_scores[name] = scores
            decision = decide_promotion(
                parent_scores["selftest"], child_scores["selftest"],
                parent_scores["dev"], child_scores["dev"],
                parent_scores["holdout"], child_scores["holdout"])
            errors = [row["evaluation_error"] for rows in child_scores.values()
                      for row in rows if "evaluation_error" in row]
            if errors:
                decision = _make_decision(False, "REJECT.EVALUATION", ", ".join(errors),
                                          decision["metrics"])
            paired = dict(decision.get("metrics") or {})
            paired["parent_split_metrics"] = {
                name: _split_summary(parent_scores[name])
                for name in SPLIT_NAMES
            }
            paired["child_split_metrics"] = {
                name: _split_summary(child_scores[name])
                for name in SPLIT_NAMES
            }
            entry.update({
                "promoted": bool(decision.get("promoted")),
                "accepted": bool(decision.get("accepted")),
                "decision": decision.get("decision", ""),
                "reject_code": decision.get("reject_code", ""),
                "reason": decision.get("reason", ""),
                "detail": decision.get("detail", ""),
                "metrics": paired,
                "paired": paired,
                "state": candidate_state,
                "child_scores": child_scores,
            })
            if decision.get("promoted"):
                parent_state = candidate_state
                parent_episodes = child_episodes
                parent_scores = child_scores
                parent_lineage_id = candidate_id
                archive["lineage"].append({
                    "generation": gen,
                    "candidate_id": candidate_id,
                    "parent_candidate_id": generation_parent,
                    "decision": "PROMOTE",
                    "patch": copy.deepcopy(patch),
                    "metrics": paired,
                })
            else:
                rejected_history.append(_rejection_feedback(entry))
            records.append(entry)

    _assert_freeze()
    archive["archive"] = records
    archive["candidates"] = records
    archive["candidate_entries"] = records
    archive["candidate_count"] = len(records)
    archive["final_state"] = parent_state
    archive["final_parent"] = parent_lineage_id
    archive["final_split_summaries"] = {
        name: _split_summary(parent_scores[name]) for name in SPLIT_NAMES
    }
    archive_path = out_dir / "archive.json"
    report_path = out_dir / "evolution_report.md"
    archive["out_dir"] = str(out_dir)
    archive["archive_path"] = str(archive_path)
    archive["report_path"] = str(report_path)
    archive_path.write_text(
        json.dumps(archive, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    _write_report(report_path, archive)
    return archive
