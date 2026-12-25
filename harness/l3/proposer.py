"""Desensitised failure digest and HTTP/backend proposer for L3 candidates."""
from __future__ import annotations

import json
import re

from ..contracts import TaskContext

T2_CODES_DEFAULT = {"SCHEMA.PROTOCOL", "FIELD.NO_EMPTY", "FOLLOWUP.COVERAGE"}


def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _verdicts_of(obj):
    verdicts = _get(obj, "verdicts", None)
    return verdicts if isinstance(verdicts, dict) else {}


def _finding_dict(finding) -> dict:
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


def _iter_findings(verdicts: dict):
    for target, verdict in (verdicts or {}).items():
        if hasattr(verdict, "findings"):
            raw = verdict.findings
        elif isinstance(verdict, dict):
            raw = verdict.get("findings") or []
        else:
            raw = []
        for finding in raw or []:
            item = _finding_dict(finding)
            yield target, item


def _is_holdout_episode(ep) -> bool:
    report = _get(ep, "report", {}) or {}
    task = _get(ep, "task", {}) or {}
    if str(_get(ep, "split", "") or "").lower() == "holdout":
        return True
    if str(report.get("split", "")).lower() == "holdout":
        return True
    if str(task.get("split", "")).lower() == "holdout":
        return True
    task_id = str(
        task.get("task_id") or report.get("task_id")
        or _get(ep, "task_id") or ""
    )
    if task_id.lower().startswith(("l3_ho_", "l3_hold")):
        return True
    return False


def _episode_id(ep) -> str:
    return str(_get(ep, "id", "") or _get(ep, "episode_id", "") or "")


def _task_id(ep) -> str:
    task = _get(ep, "task", {}) or {}
    report = _get(ep, "report", {}) or {}
    return str(
        task.get("task_id") or report.get("task_id")
        or _get(ep, "task_id") or _get(ep, "scenario") or ""
    )


def _target_tools_for(ep, codes: set) -> set:
    report = _get(ep, "report", {}) or {}
    tools = set()
    direct_tools = _get(ep, "target_tools", None)
    if isinstance(direct_tools, (list, tuple, set)):
        tools.update(str(item) for item in direct_tools if str(item).strip())
    for round_item in _get(ep, "l1_rounds", None) or report.get("l1_rounds") or []:
        if not isinstance(round_item, dict):
            continue
        for patch in round_item.get("patches") or []:
            if isinstance(patch, dict) and patch.get("target_tool"):
                tools.add(str(patch["target_tool"]))
    for key, tool in (("t2_error", "T2"), ("t4_error", "T4"), ("t5_error", "T5")):
        if report.get(key):
            tools.add(tool)
    for code in codes:
        if code in T2_CODES_DEFAULT:
            tools.add("T2")
        elif code == "SCHEMA.COVARIATES":
            tools.add("T5")
        elif code:
            tools.add("T4")
    return tools


def _failures_for_episode(ep) -> tuple:
    codes = set()
    messages = []
    for _target, finding in _iter_findings(_verdicts_of(ep)):
        if str(finding.get("status", "")).lower() != "fail":
            continue
        assertion = str(finding.get("assertion") or "")
        code = str(finding.get("code") or assertion or "")
        if code:
            codes.add(code)
        message = str(finding.get("message") or "")
        if assertion or code or message:
            text = " ".join(
                part for part in (assertion, message) if part
            ).strip()
            if text:
                messages.append(text)
        where = finding.get("where")
        if isinstance(where, dict):
            for sub in where.get("sub_errors") or []:
                if isinstance(sub, dict) and sub.get("code"):
                    codes.add(str(sub["code"]))
    report = _get(ep, "report", {}) or {}
    for code in report.get("failure_codes") or []:
        if code:
            codes.add(str(code))
    return codes, messages


def _desensitised_summary(codes: set, messages: list,
                          max_chars: int) -> str:
    parts = []
    for message in messages[:6]:
        text = re.sub(r"\s+", " ", message).strip()
        if text:
            parts.append(text[:200])
    if not parts:
        parts = [", ".join(sorted(codes))]
    summary = "; ".join(part for part in parts if part)
    if max_chars is not None and max_chars >= 0:
        summary = summary[:int(max_chars)]
    return summary


def build_failure_digest(episodes: list,
                         max_chars_per_sample: int = 800) -> dict:
    """Aggregate selftest/dev failures without any holdout text."""
    try:
        from .runner import score_episode
    except Exception:  # pragma: no cover - defensive fallback
        score_episode = None

    failure_code_counts: dict = {}
    target_tool_counts: dict = {}
    hard_pass_count = 0
    total_count = 0
    tier_total = 0
    samples = []
    episode_ids = []

    for ep in episodes or []:
        if _is_holdout_episode(ep):
            continue
        total_count += 1
        failure_codes, messages = _failures_for_episode(ep)
        target_tools = _target_tools_for(ep, failure_codes)
        if score_episode is not None:
            try:
                score = score_episode(ep)
            except Exception:
                score = {}
        else:
            score = {}
        hard_pass = int(score.get("hard_pass", 0) or 0)
        tier_score = int(score.get("tier_score", 0) or 0)
        hard_pass_count += hard_pass
        tier_total += tier_score
        for code in sorted(failure_codes):
            failure_code_counts[code] = failure_code_counts.get(code, 0) + 1
        for tool in sorted(target_tools):
            target_tool_counts[tool] = target_tool_counts.get(tool, 0) + 1
        eid = _episode_id(ep)
        if eid and failure_codes and len(samples) < 12:
            episode_ids.append(eid)
            samples.append({
                "episode_id": eid,
                "task_id": _task_id(ep),
                "failure_codes": sorted(failure_codes),
                "target_tools": sorted(target_tools),
                "summary": _desensitised_summary(
                    failure_codes, messages, max_chars_per_sample),
            })

    avg_tier_score = round(tier_total / total_count, 4) if total_count else 0.0
    return {
        "failure_code_counts": dict(sorted(failure_code_counts.items())),
        "target_tool_counts": dict(sorted(target_tool_counts.items())),
        "hard_pass_count": hard_pass_count,
        "total_count": total_count,
        "avg_tier_score": avg_tier_score,
        "samples": samples,
        "failure_samples": samples,
        "episode_ids": episode_ids,
    }


def _strip_fences(text: str) -> str:
    text = (text or "").strip()
    blocks = re.findall(
        r"```(?:json|JSON)?\s*(.*?)```", text, re.S
    )
    if blocks:
        return blocks[0].strip()
    return text


def _parse_json_value(output):
    if isinstance(output, (list, dict)):
        return output
    if not isinstance(output, str):
        return None
    cleaned = _strip_fences(output)
    candidates = [cleaned]
    decoder = json.JSONDecoder()
    for text in candidates:
        try:
            return json.loads(text)
        except (ValueError, json.JSONDecodeError):
            pass
    # Find any embedded JSON array/object inside surrounding prose.
    for text in (cleaned, output):
        for index, char in enumerate(text):
            if char not in "[{":
                continue
            try:
                value, _end = decoder.raw_decode(text, index)
            except (ValueError, json.JSONDecodeError):
                continue
            if _candidate_items(value):
                return value
    return None


def _candidate_items(parsed) -> list:
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    if isinstance(parsed, dict):
        for key in ("candidates", "patches", "ops_list"):
            value = parsed.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        if "ops" in parsed:
            return [parsed]
        values = [value for value in parsed.values() if isinstance(value, dict)]
        if values and all("ops" in value for value in values):
            return values
    return []


def _backend_proposer_tool(backend) -> str:
    models = getattr(backend, "models", None)
    base_urls = getattr(backend, "base_urls", None)
    if isinstance(models, dict) or isinstance(base_urls, dict):
        models = models if isinstance(models, dict) else {}
        base_urls = base_urls if isinstance(base_urls, dict) else {}
        has_proposer = ("PROPOSER" in models) or ("PROPOSER" in base_urls)
        if not has_proposer:
            if ("SYNTH" in models) or ("SYNTH" in base_urls):
                return "SYNTH"
            if ("T4" in models) or ("T4" in base_urls):
                return "T4"
    return "PROPOSER"


def _build_proposer_prompt(parent_state: dict, failure_digest: dict,
                           n_candidates: int, gen: int, rejected_history=None) -> str:
    feedback = ""
    if rejected_history:
        feedback = ("\n\nPrior rejected candidates (DO NOT repeat these mistakes):\n"
                    + json.dumps(rejected_history[-8:], ensure_ascii=False, separators=(",", ":")))
    schema = {
        "candidate_id": f"gen{gen}_cand1",
        "rationale": "why this patch addresses the digest failures",
        "ops": [
            {
                "target": "prompt_slot | routing_policy | t3_synonyms | param",
                "path": ("t2_protocol.txt | t4_sql.txt | t5_covariates.txt | "
                         "cohorts_backtrack_round1 | rule_overrides.CODE.DOMAIN | "
                         "synonyms | budget_tokens | max_l1_rounds | "
                         "max_patches | inject_episodic_hints"),
                "op": "append | replace | set",
                "value": "new value (string/list/bool/int/object)",
                "failure_code": "CODE.DOMAIN",
                "evidence": ["ep_..."],
            }
        ],
    }
    return (
        "You are evolving the outer procedural memory of a clinical-trial "
        "harness. Propose candidate patches based ONLY on the desensitised "
        "failure digest below.\n\n"
        "Hard rules:\n"
        "- Return a JSON array of exactly "
        f"{n_candidates} candidate objects (generation {gen}).\n"
        "- Every candidate has candidate_id, rationale and 1 to 3 ops.\n"
        "- Prefer focused 1–2 atomic ops per candidate. Never bundle 3 unrelated changes.\n"
        "- SQL functions: ONLY julianday() and date() — NEVER suggest TRIM, LTRIM, RTRIM, CAST, SUBSTR, COALESCE.\n"
        "- Every op MUST cite a failure_code and only episode_ids showing that code from "
        "failure_digest.samples in evidence.\n"
        "- Allowed targets: prompt_slot, routing_policy, t3_synonyms, param.\n"
        "- Allowed prompt slots: t2_protocol.txt, t4_sql.txt, t5_covariates.txt "
        "(value <= 1200 chars).\n"
        "- Allowed routing paths: cohorts_backtrack_round1, t2_codes, "
        "rule_overrides.<CODE>, rule_overrides, order_prefix.\n"
        "- Allowed t3_synonyms path: synonyms (append {pattern, expansion}).\n"
        "- Allowed param paths: budget_tokens [800,3000], max_l1_rounds [1,5], "
        "max_patches [1,5], inject_episodic_hints (bool).\n"
        "- Never touch verifier, sqlparse, dataset, knowledge or "
        "split_manifest, and never copy holdout question text.\n\n"
        "Current parent state JSON:\n"
        + json.dumps(parent_state, ensure_ascii=False, indent=2)
        + "\n\nDesensitised failure digest JSON:\n"
        + json.dumps(failure_digest, ensure_ascii=False, indent=2)
        + feedback
        + "\n\nPatch schema example:\n"
        + json.dumps(schema, ensure_ascii=False, indent=2)
        + "\n\nReturn JSON only."
    )


def propose_candidates(parent_state: dict, failure_digest: dict, backend,
                       n_candidates: int = 2, gen: int = 1, rejected_history=None) -> list:
    """Ask the backend for ``n_candidates`` patches and parse them robustly."""
    if backend is None:
        raise ValueError("propose_candidates requires a backend")
    prompt = _build_proposer_prompt(
        parent_state or {}, failure_digest or {},
        int(n_candidates), int(gen), rejected_history)
    ctx = TaskContext()
    ctx.extra["proposer"] = True
    ctx.extra["generation"] = int(gen)
    ctx.extra["n_candidates"] = int(n_candidates)
    tool = _backend_proposer_tool(backend)
    result = backend.generate(tool, prompt, ctx)
    if isinstance(result, dict) and "output" in result:
        output = result.get("output")
    elif isinstance(result, dict) and any(
            key in result for key in ("ops", "candidates", "patches")):
        output = result
    else:
        output = result
    parsed = _parse_json_value(output)
    items = _candidate_items(parsed)
    if not items:
        raise ValueError("proposer returned no parseable candidates")
    output_patches = []
    for index, item in enumerate(items[:max(0, int(n_candidates))]):
        # Reject unpaired surrogates and non-finite numbers before archiving.
        json.dumps(item, ensure_ascii=False, allow_nan=False).encode("utf-8")
        patch = dict(item)
        if not patch.get("candidate_id"):
            patch["candidate_id"] = f"gen{int(gen)}_cand{index + 1}"
        patch["candidate_id"] = str(patch["candidate_id"])
        output_patches.append(patch)
    return output_patches
