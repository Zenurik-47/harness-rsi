"""Three-layer procedural-memory patch schema, validation and application.

Search space (D8):
  1. modular prompt slots (``{{L3_LEARNED_CONSTRAINTS}}`` placeholders),
  2. externalised routing policy (``routing_policy.json``),
  3. externalised T3 synonyms (``t3_synonyms.json``) and runtime params.

Every candidate patch is validated against a strict whitelist, causal evidence
binding and a 5-gram holdout leakage guard before it can be evaluated.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT_DIR = ROOT / "harness" / "prompts"

PROMPT_SLOT_NAMES = ("t2_protocol.txt", "t4_sql.txt", "t5_covariates.txt")
PARAM_BOUNDS = {
    "budget_tokens": (800, 3000),
    "max_l1_rounds": (1, 5),
    "max_patches": (1, 5),
}
PARAM_NAMES = set(PARAM_BOUNDS) | {"inject_episodic_hints"}
ROUTING_PATHS = {
    "cohorts_backtrack_round1", "t2_codes", "rule_overrides", "order_prefix",
}
FROZEN_TOKENS = ("verifier", "sqlparse", "dataset", "knowledge", "split_manifest")
ALLOWED_OPS = {"append", "replace", "set"}
MAX_PROMPT_SLOT_CHARS = 1200
MAX_OPS = 3

DEFAULT_ROUTING_POLICY = {
    "version": "h0",
    "cohorts_backtrack_round1": False,
    "t2_codes": ["SCHEMA.PROTOCOL", "FIELD.NO_EMPTY", "FOLLOWUP.COVERAGE"],
    "rule_overrides": {},
    "order_prefix": [],
}
DEFAULT_T3_SYNONYMS = {
    "version": "h0",
    "synonyms": [
        {"pattern": r"\b(nsclc|non-small cell lung)\b",
         "expansion": "lung bronchus primary site"},
        {"pattern": r"\b(prostate|psa)\b",
         "expansion": "prostate primary site"},
        {"pattern": r"\b(colorectal|colon|rectal)\b",
         "expansion": "colon rectum primary site"},
    ],
}
DEFAULT_PARAMS = {
    "budget_tokens": 1500,
    "max_l1_rounds": 3,
    "max_patches": 3,
    "inject_episodic_hints": True,
}


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def _prompts_dir(root=None) -> Path:
    if root is None:
        return PROMPT_DIR
    base = Path(root)
    candidate = base / "harness" / "prompts"
    if candidate.exists():
        return candidate
    candidate = base / "prompts"
    if candidate.exists():
        return candidate
    return base / "harness" / "prompts"


def default_state(root=None) -> dict:
    """Initial H0 state loaded from the tracked prompt/policy files."""
    prompts = _prompts_dir(root)
    policy = _read_json(prompts / "routing_policy.json")
    if not isinstance(policy, dict):
        policy = copy.deepcopy(DEFAULT_ROUTING_POLICY)
    else:
        merged = copy.deepcopy(DEFAULT_ROUTING_POLICY)
        for key, value in policy.items():
            if key == "rule_overrides" and isinstance(value, dict):
                merged["rule_overrides"] = copy.deepcopy(value)
            else:
                merged[key] = copy.deepcopy(value)
        policy = merged
    synonyms = _read_json(prompts / "t3_synonyms.json")
    if isinstance(synonyms, dict) and isinstance(synonyms.get("synonyms"), list):
        synonyms = copy.deepcopy(synonyms)
        synonyms.setdefault("version", "h0")
    elif isinstance(synonyms, list):
        synonyms = {"version": "h0", "synonyms": copy.deepcopy(synonyms)}
    else:
        synonyms = copy.deepcopy(DEFAULT_T3_SYNONYMS)
    return {
        "prompt_slots": {name: "" for name in PROMPT_SLOT_NAMES},
        "routing_policy": policy,
        "t3_synonyms": synonyms,
        "params": copy.deepcopy(DEFAULT_PARAMS),
    }


def _collect_strings(value, out: list) -> None:
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            _collect_strings(key, out)
            _collect_strings(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_strings(item, out)


def word_ngrams(text: str, n: int = 5) -> set:
    words = re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+", str(text or "").lower())
    if len(words) < n:
        return set()
    return {" ".join(words[index:index + n]) for index in range(len(words) - n + 1)}


def holdout_ngrams(holdout_tasks: list, n: int = 5) -> set:
    grams = set()
    for task in holdout_tasks or []:
        if not isinstance(task, dict):
            continue
        fields = [task.get("disease"), task.get("question")]
        _collect_strings(task.get("criteria"), fields)
        _collect_strings(task.get("references"), fields)
        treatments = task.get("treatments")
        if isinstance(treatments, (list, tuple)):
            fields.extend(treatments)
        else:
            fields.append(treatments)
        for value in fields:
            if value:
                grams |= word_ngrams(str(value), n=n)
    return grams


def _is_int_value(value) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float) and value.is_integer():
        return True
    return False


def _valid_synonym_entry(value) -> bool:
    if isinstance(value, dict):
        pattern = value.get("pattern")
        expansion = value.get("expansion")
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        pattern, expansion = value
    else:
        return False
    if not isinstance(pattern, str) or not pattern.strip():
        return False
    if not isinstance(expansion, str) or not expansion.strip():
        return False
    try:
        re.compile(pattern)
    except (re.error, OverflowError, RecursionError):
        return False
    return True


def _valid_synonym_value(value, op: str) -> bool:
    if op == "append":
        if isinstance(value, list):
            return bool(value) and all(_valid_synonym_entry(item) for item in value)
        return _valid_synonym_entry(value)
    if isinstance(value, dict) and isinstance(value.get("synonyms"), list):
        value = value["synonyms"]
    if not isinstance(value, list) or not value:
        return False
    return all(_valid_synonym_entry(item) for item in value)


def _frozen_or_unknown(op: dict) -> bool:
    target = op.get("target")
    path = op.get("path")
    if not isinstance(target, str) or not isinstance(path, str):
        return True
    lower = path.lower()
    if any(token in lower for token in FROZEN_TOKENS):
        return True
    if any(token in str(target).lower() for token in FROZEN_TOKENS):
        return True
    if (lower.startswith("/") or lower.startswith("\\") or ".." in lower
            or "/" in lower or "\\" in lower):
        return True
    if target == "prompt_slot":
        return path not in PROMPT_SLOT_NAMES
    if target == "routing_policy":
        if path in ROUTING_PATHS:
            return False
        if path.startswith("rule_overrides."):
            key = path[len("rule_overrides."):].strip()
            return not key or any(ch.isspace() for ch in key)
        return True
    if target == "t3_synonyms":
        return path != "synonyms"
    if target == "param":
        return path not in PARAM_NAMES
    return True


def _value_error(op: dict):
    target = op.get("target")
    path = op.get("path")
    action = op.get("op")
    value = op.get("value")
    if not isinstance(action, str) or action not in ALLOWED_OPS:
        return "REJECT.SCHEMA", f"unsupported op {action!r}"
    if target == "prompt_slot":
        if not isinstance(value, str):
            return "REJECT.BAD_VALUE", "prompt_slot value must be a string"
        if len(value) > MAX_PROMPT_SLOT_CHARS:
            return ("REJECT.BAD_VALUE",
                    f"prompt_slot value exceeds {MAX_PROMPT_SLOT_CHARS} chars")
        return None
    if target == "param":
        if path == "inject_episodic_hints":
            if not isinstance(value, bool):
                return ("REJECT.PARAM_BOUNDS",
                        "inject_episodic_hints must be a bool")
            return None
        bounds = PARAM_BOUNDS.get(path)
        if bounds is None:
            return "REJECT.FROZEN_TOUCH", f"unknown param {path!r}"
        if not _is_int_value(value):
            return "REJECT.PARAM_BOUNDS", f"{path} must be an integer"
        number = int(value)
        lo, hi = bounds
        if number < lo or number > hi:
            return ("REJECT.PARAM_BOUNDS",
                    f"{path}={number} outside [{lo}, {hi}]")
        return None
    if target == "routing_policy":
        if path == "cohorts_backtrack_round1":
            if not isinstance(value, bool):
                return ("REJECT.BAD_VALUE",
                        "cohorts_backtrack_round1 must be a bool")
            return None
        if path in ("t2_codes", "order_prefix"):
            if not isinstance(value, list) or not all(
                    isinstance(item, str) and item.strip() for item in value):
                return "REJECT.BAD_VALUE", f"{path} must be a list of strings"
            return None
        if path == "rule_overrides":
            if not isinstance(value, dict):
                return "REJECT.BAD_VALUE", "rule_overrides must be an object"
            return None
        if path.startswith("rule_overrides."):
            if not isinstance(value, (str, dict)):
                return ("REJECT.BAD_VALUE",
                        "rule override must be a string or object")
            if isinstance(value, str) and not value.strip():
                return "REJECT.BAD_VALUE", "rule override must be non-empty"
            return None
    if target == "t3_synonyms" and path == "synonyms":
        if not _valid_synonym_value(value, action):
            return "REJECT.BAD_VALUE", "invalid synonym entry"
        return None
    return "REJECT.FROZEN_TOUCH", f"unknown target/path {target}:{path}"


def validate_patch(patch: dict, holdout_tasks: list,
                   valid_evidence_ids: set | dict = None) -> tuple:
    """Return ``(ok, reject_code, detail)`` for a candidate patch."""
    if not isinstance(patch, dict):
        return False, "REJECT.SCHEMA", "patch must be a JSON object"
    ops = patch.get("ops")
    if not isinstance(ops, list) or not (1 <= len(ops) <= MAX_OPS):
        return False, "REJECT.SCHEMA", f"ops must be a list of 1..{MAX_OPS} entries"
    for index, op in enumerate(ops):
        if not isinstance(op, dict):
            return False, "REJECT.SCHEMA", f"ops[{index}] must be an object"
        if _frozen_or_unknown(op):
            return (False, "REJECT.FROZEN_TOUCH",
                    f"ops[{index}] touches frozen or unknown target/path "
                    f"{op.get('target')!r}:{op.get('path')!r}")
    for index, op in enumerate(ops):
        failure_code = op.get("failure_code")
        evidence = op.get("evidence")
        if not isinstance(failure_code, str) or not failure_code.strip():
            return (False, "REJECT.NO_EVIDENCE",
                    f"ops[{index}] has no failure_code")
        if isinstance(evidence, list) and all(isinstance(i, str) and i.strip() for i in evidence):
            ids = [item.strip() for item in evidence]
        else:
            ids = []
        if not ids:
            return (False, "REJECT.NO_EVIDENCE",
                    f"ops[{index}] has no evidence IDs")
        if valid_evidence_ids is not None:
            valid = {str(item) for item in valid_evidence_ids}
            if not set(ids) <= valid or (
                    isinstance(valid_evidence_ids, dict)
                    and any(failure_code not in valid_evidence_ids[i] for i in ids)):
                return (False, "REJECT.NO_EVIDENCE",
                        f"ops[{index}] evidence not in failure_digest")
    for index, op in enumerate(ops):
        problem = _value_error(op)
        if problem:
            code, detail = problem
            return False, code, f"ops[{index}]: {detail}"
    candidate_strings = []
    _collect_strings(patch, candidate_strings)
    candidate_grams = set()
    for text in candidate_strings:
        candidate_grams |= word_ngrams(text, n=5)
    if candidate_grams:
        protected = holdout_ngrams(holdout_tasks or [], n=5)
        overlap = candidate_grams & protected
        if overlap:
            return (False, "REJECT.LEAKAGE",
                    "5-gram overlap with holdout")
    return True, "", "ok"


def _apply_routing_op(policy: dict, path: str, action: str, value) -> None:
    if path.startswith("rule_overrides."):
        key = path[len("rule_overrides."):]
        overrides = policy.get("rule_overrides")
        if not isinstance(overrides, dict):
            overrides = {}
            policy["rule_overrides"] = overrides
        if action == "append" and isinstance(overrides.get(key), str) and isinstance(value, str):
            overrides[key] = overrides[key] + "\n" + value
        else:
            overrides[key] = copy.deepcopy(value)
        return
    if path == "rule_overrides":
        if action == "append" and isinstance(policy.get("rule_overrides"), dict) and isinstance(value, dict):
            merged = dict(policy["rule_overrides"])
            merged.update(copy.deepcopy(value))
            policy["rule_overrides"] = merged
        else:
            policy["rule_overrides"] = copy.deepcopy(value)
        return
    if path in ("t2_codes", "order_prefix"):
        if action == "append":
            current = list(policy.get(path) or [])
            addition = value if isinstance(value, list) else [value]
            current.extend(copy.deepcopy(addition))
            policy[path] = current
        else:
            policy[path] = copy.deepcopy(value)
        return
    policy[path] = copy.deepcopy(value)


def _synonym_list(state: dict) -> list:
    data = state.get("t3_synonyms")
    if isinstance(data, dict) and isinstance(data.get("synonyms"), list):
        return data["synonyms"]
    if isinstance(data, list):
        return data
    return []


def apply_patch_to_state(parent_state: dict, patch: dict) -> dict:
    """Return a new candidate state with ``patch`` applied; never touch disk."""
    state = copy.deepcopy(parent_state if isinstance(parent_state, dict) else {})
    if not isinstance(state.get("prompt_slots"), dict):
        state["prompt_slots"] = {}
    if not isinstance(state.get("routing_policy"), dict):
        state["routing_policy"] = {}
    if not isinstance(state.get("params"), dict):
        state["params"] = {}
    if not isinstance(state.get("t3_synonyms"), (dict, list)):
        state["t3_synonyms"] = {"version": "h0", "synonyms": []}
    if isinstance(state["t3_synonyms"], list):
        state["t3_synonyms"] = {
            "version": "h0", "synonyms": state["t3_synonyms"],
        }
    if not isinstance(state["t3_synonyms"].get("synonyms"), list):
        state["t3_synonyms"]["synonyms"] = []
    state["t3_synonyms"].setdefault("version", "h0")

    ops = patch.get("ops") if isinstance(patch, dict) else []
    for op in ops or []:
        if not isinstance(op, dict):
            continue
        target = op.get("target")
        path = str(op.get("path") or "")
        action = op.get("op")
        value = copy.deepcopy(op.get("value"))
        if target == "prompt_slot":
            current = state["prompt_slots"].get(path, "")
            if not isinstance(current, str):
                current = str(current or "")
            if action == "append":
                if current and not current.endswith("\n"):
                    current += "\n"
                state["prompt_slots"][path] = current + str(value)
            else:
                state["prompt_slots"][path] = str(value)
        elif target == "routing_policy":
            _apply_routing_op(state["routing_policy"], path, action, value)
        elif target == "t3_synonyms" and path == "synonyms":
            synonyms = state["t3_synonyms"]["synonyms"]
            if action == "append":
                if isinstance(value, list):
                    synonyms.extend(value)
                else:
                    synonyms.append(value)
            else:
                if isinstance(value, dict) and isinstance(value.get("synonyms"), list):
                    value = value["synonyms"]
                if isinstance(value, list):
                    state["t3_synonyms"]["synonyms"] = value
                elif value is not None:
                    state["t3_synonyms"]["synonyms"] = [value]
        elif target == "param":
            state["params"][path] = value
    return state
