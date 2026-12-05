"""Synthesize a new target trial from arms of several registered trials.

The paper's retrieval step is not a menu of ready-made studies. It returns
records with a question and a set of treatment arms; the researcher selects
arms, including arms that never met head-to-head, and the agent turns that
selection into one new protocol.

Two paths share the same output contract:

* synthesize() is the deterministic scripted/demo template. Its source is
  "local-template" and its latency is 0 by construction.
* synthesize_with_model() calls the configured backend. HTTP backends get a
  dedicated synthesis prompt; the TTE backend reuses its native /generate
  endpoint and derives the design from the returned protocol. Its source and
  latency come from the backend metadata, so the screen cannot mistake it for
  a local template.
"""
from __future__ import annotations

import json
import re
import time

from .backends.base import BackendError
from .contracts import TaskContext
from .tools.base import load_prompt, render

ARM_TOKEN = re.compile(r"^\s*(\d+)\s*([a-zA-Z])\s*$")
_JSON_FENCE = re.compile(r"^\s*\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60\s*$", re.IGNORECASE)
_PLACEHOLDER_NAMES = {
    "", "n/a", "na", "none", "null", "unknown", "not applicable", "not available",
    "unnamed arm", "-", "--",
}


def clean_arm_name(value) -> str:
    """Return a usable arm name, or an empty string for a placeholder."""
    name = " ".join(str(value or "").split())
    if name.lower().strip(" .:-") in _PLACEHOLDER_NAMES:
        return ""
    return name


def flatten_arms(trials: list) -> list:
    """Return every usable arm with its parent trial attached."""
    arms = []
    for trial in trials:
        for arm in trial.get("arms") or []:
            name = clean_arm_name(arm.get("name"))
            if not name:
                continue
            item = dict(arm)
            item["name"] = name
            item["nct_id"] = trial.get("nct_id", "")
            item["trial_title"] = trial.get("title", "")
            item["trial_question"] = trial.get("question") or trial.get("summary", "")
            arms.append(item)
    return arms


def arm_map(arms: list) -> dict:
    return {str(arm.get("id", "")).lower(): arm for arm in arms}


def parse_selection(raw: str, arms: list) -> tuple:
    """Parse '1a, 1b, 4a' into arm records; return (selected, bad_tokens)."""
    mapping = arm_map(arms)
    selected, seen, bad = [], set(), []
    for token in re.split(r"[,;\s]+", (raw or "").strip()):
        if not token:
            continue
        match = ARM_TOKEN.match(token)
        if not match:
            bad.append(token)
            continue
        key = f"{int(match.group(1))}{match.group(2).lower()}"
        if key not in mapping:
            bad.append(token)
            continue
        if key not in seen:
            seen.add(key)
            selected.append(mapping[key])
    return selected, bad


def _question(disease: str, arms: list, age_floor: int) -> str:
    names = [str(arm.get("name", "")) for arm in arms]
    if len(names) == 2:
        comparison = f"{names[0]} compared with {names[1]}"
    elif len(names) == 3:
        comparison = f"{names[0]}, {names[1]}, and {names[2]}"
    else:
        comparison = ", ".join(names[:-1]) + f", and {names[-1]}"
        comparison = f"the following strategies: {comparison}"
    return (f"Among patients aged {age_floor} years or older with {disease}, "
            f"does {comparison} improve overall survival?")


def _group_references(arms: list) -> list:
    grouped = {}
    for arm in arms:
        key = arm.get("nct_id", "")
        item = grouped.setdefault(key, {
            "nct_id": key,
            "title": arm.get("trial_title", ""),
            "question": arm.get("trial_question", ""),
            "arm_ids": [],
        })
        item["arm_ids"].append(arm.get("id", ""))
    return list(grouped.values())


def _assemble(disease: str, arms: list, question: str, design: str,
              outcomes: list, rationale: str, age_floor: int = None,
              source: str = "", model: str = "", latency_ms: int = 0,
              prompt_hash: str = "", method: str = "", protocol: dict = None) -> dict:
    if len(arms) < 2:
        raise ValueError("select at least two arms")
    names = [str(arm.get("name", "")) for arm in arms]
    modalities = {str(arm.get("modality", "")) for arm in arms}
    floor = max(int(arm.get("age_floor", 40) or 40) for arm in arms)
    if age_floor is not None:
        try:
            floor = max(floor, int(age_floor))
        except (TypeError, ValueError):
            pass
    expected = 2 if floor >= 65 else 12
    references = _group_references(arms)
    result = {
        "question": str(question or "").strip() or _question(disease, arms, floor),
        "design": str(design or "").strip(),
        "outcomes": [str(item) for item in (outcomes or []) if str(item).strip()],
        "treatments": names,
        "age_floor": floor,
        "expected": expected,
        "modalities": sorted(modalities),
        "references": references,
        "rationale": str(rationale or "").strip(),
        "source": source or "local-template",
        "model": model,
        "latency_ms": int(latency_ms or 0),
        "prompt_hash": prompt_hash,
        "method": method or ("local template (no model call)" if not source or source == "local-template"
                             else f"{source} model"),
    }
    if protocol is not None:
        result["protocol"] = protocol
    return result


def synthesize(disease: str, arms: list) -> dict:
    """Build the design frame locally; used only by the scripted demo backend."""
    if len(arms) < 2:
        raise ValueError("select at least two arms")
    design = (f"New target trial synthesized from {len(arms)} reference arms "
              f"across {len(_group_references(arms))} registered trials; retrospective "
              "cohort; 24-month follow-up")
    return _assemble(
        disease, arms,
        question=_question(disease, arms, max(int(arm.get("age_floor", 40) or 40) for arm in arms)),
        design=design,
        outcomes=["Overall survival", "Treatment timing"],
        rationale=("The selected arms come from separate records; no single record tests the "
                   "full comparison, so the protocol below is a new target trial built from "
                   "that evidence rather than a copy of one trial."),
        source="local-template",
        method="local template (no model call)",
    )


def _json_object(text):
    if isinstance(text, dict):
        return text
    if not isinstance(text, str):
        return None
    cleaned = _JSON_FENCE.sub("", text).strip()
    for candidate in (cleaned, cleaned[cleaned.find("{"):cleaned.rfind("}") + 1]):
        if not candidate:
            continue
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def _outcomes_from_protocol(protocol: dict) -> list:
    outcomes = []
    for key in ("primary_outcomes", "secondary_outcomes"):
        for item in protocol.get(key) or []:
            if isinstance(item, dict):
                measure = item.get("measure") or item.get("name") or item.get("description")
            else:
                measure = item
            if measure and str(measure).strip() not in outcomes:
                outcomes.append(str(measure).strip())
    return outcomes


def _protocol_metadata(protocol: dict) -> tuple:
    allocation = str(protocol.get("allocation") or "").strip()
    assignment = str(protocol.get("intervention_model") or "").strip()
    timeframe = ""
    for item in protocol.get("primary_outcomes") or []:
        if isinstance(item, dict) and item.get("timeFrame"):
            timeframe = str(item["timeFrame"]).strip()
            break
    parts = [part for part in (allocation, assignment, timeframe) if part]
    return "; ".join(parts)


def _from_protocol(disease: str, arms: list, protocol: dict) -> dict:
    question = str(protocol.get("question") or "").strip()
    if not question:
        question = _question(disease, arms, max(int(arm.get("age_floor", 40) or 40) for arm in arms))
    outcomes = _outcomes_from_protocol(protocol) or ["Overall survival"]
    references = _group_references(arms)
    design = (f"New target trial generated by the protocol model from {len(arms)} selected "
              f"arms across {len(references)} registered trial(s)")
    metadata = _protocol_metadata(protocol)
    if metadata:
        design += f"; {metadata}"
    rationale = ("The protocol model received the selected arms as one comparison and returned "
                 "one protocol; no single source record was copied. The design is conditioned "
                 "on the selected arms, not retrieved as a ready-made study.")
    return _assemble(
        disease, arms, question=question, design=design, outcomes=outcomes,
        rationale=rationale, age_floor=None, protocol=protocol,
    )


def synthesize_with_model(backend, disease: str, arms: list) -> dict:
    """Ask a live backend to define the new target trial."""
    if len(arms) < 2:
        raise ValueError("select at least two arms")
    if backend is None:
        raise BackendError("SYNTH.NO_BACKEND", "no backend configured for model synthesis")
    names = [str(arm.get("name", "")) for arm in arms]
    arm_lines = []
    for arm in arms:
        detail = str(arm.get("description") or "").strip()
        suffix = f" | detail: {detail[:400]}" if detail and detail != arm.get("name") else ""
        arm_lines.append(
            f"- {arm.get('id', '')} | {arm.get('name', '')} | "
            f"modality {arm.get('modality', 'other')} | "
            f"{arm.get('nct_id', '')}: {arm.get('trial_title', '')}{suffix}")
    prompt = render(
        load_prompt("synthesis.txt"),
        DISEASE=disease,
        ARMS="\n".join(arm_lines),
    )
    start = time.perf_counter()
    ctx = TaskContext()
    ctx.extra["synthesis_arms"] = [dict(arm) for arm in arms]
    backend_name = str(getattr(backend, "name", "") or "")
    if backend_name == "tte":
        ctx.extra["t2_task"] = {"disease": disease, "treatments": names}
        result = backend.generate("T2", prompt, ctx)
        protocol = result.get("output")
        if not isinstance(protocol, dict) or not protocol:
            raise BackendError("SYNTH.BAD_SHAPE", "TTE /generate returned no protocol object")
        design = _from_protocol(disease, arms, protocol)
    else:
        result = backend.generate("SYNTH", prompt, ctx)
        payload = _json_object(result.get("output"))
        if not isinstance(payload, dict):
            raise BackendError("SYNTH.BAD_SHAPE", "model synthesis output is not a JSON object")
        question = str(payload.get("question") or "").strip()
        design_text = str(payload.get("design") or "").strip()
        outcomes = payload.get("outcomes")
        if isinstance(outcomes, str):
            outcomes = [outcomes]
        if not isinstance(outcomes, list) or not outcomes:
            raise BackendError("SYNTH.BAD_SHAPE", "model synthesis output has no outcomes list")
        rationale = str(payload.get("rationale") or "").strip()
        design = _assemble(
            disease, arms, question=question, design=design_text,
            outcomes=outcomes, rationale=rationale,
            age_floor=payload.get("age_floor"),
        )
    meta = result.get("meta") or {}
    latency_ms = int(meta.get("latency_ms") or ((time.perf_counter() - start) * 1000))
    design.update({
        "source": backend_name or "model",
        "model": str(meta.get("model_version") or backend_name or "model"),
        "latency_ms": latency_ms,
        "prompt_hash": str(meta.get("prompt_hash") or ""),
        "method": f"{backend_name or 'model'} model call",
    })
    return design
