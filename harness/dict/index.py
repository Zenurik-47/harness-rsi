"""BM25 retrieval over variable chunks + the T3 variable bundle renderer."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set("the a an of and or to in on for with without at by from is are be as not no "
           "patients patient who whom which that this these those".split())
PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"
T3_SYNONYMS_PATH = PROMPT_DIR / "t3_synonyms.json"

EXPAND = [
    (re.compile(r"\b(female|women|woman)\b", re.I), "sex gender"),
    (re.compile(r"\bage\b", re.I), "age at diagnosis years"),
    (re.compile(r"\b(tumou?r size|size)\b", re.I), "tumor size millimeters"),
    (re.compile(r"\b(lumpectomy|breast.conserving|conserving surgery)\b", re.I),
     "surgery primary site breast conserving"),
    (re.compile(r"\bmaste?ctomy\b", re.I), "surgery primary site"),
    (re.compile(r"\b(months|timing|within \d+ months)\b", re.I),
     "months from diagnosis to treatment"),
    (re.compile(r"\b(malignant|malignancy|behaviou?r|in situ)\b", re.I), "behavior code ICD-O-3"),
    (re.compile(r"\b(extent|stage|metasta)\w*\b", re.I), "extent of disease"),
    (re.compile(r"\b(survival|follow.?up)\b", re.I), "survival months follow-up"),
]


def tokenize(text: str) -> list:
    return [t for t in TOKEN_RE.findall((text or "").lower()) if t not in STOP and len(t) > 1]


def load_t3_synonyms(path=None) -> list:
    target = Path(path) if path is not None else T3_SYNONYMS_PATH
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return []
    if isinstance(raw, dict):
        raw = raw.get("synonyms") or []
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        normalized = _normalize_synonym_entry(item)
        if normalized:
            out.append(normalized)
    return out


def _normalize_synonym_entry(item):
    if isinstance(item, dict):
        pattern = item.get("pattern")
        expansion = item.get("expansion")
    elif isinstance(item, (list, tuple)) and len(item) == 2:
        pattern, expansion = item
    else:
        return None
    if not isinstance(pattern, str) or not pattern.strip():
        return None
    if not isinstance(expansion, str) or not expansion.strip():
        return None
    return {"pattern": pattern, "expansion": expansion}


def _normalize_synonyms(value) -> list:
    if value is None:
        return []
    if isinstance(value, dict):
        if isinstance(value.get("synonyms"), list):
            value = value["synonyms"]
        elif "pattern" in value and "expansion" in value:
            value = [value]
        else:
            return []
    if not isinstance(value, (list, tuple)):
        return []
    out = []
    for item in value:
        normalized = _normalize_synonym_entry(item)
        if normalized:
            out.append(normalized)
    return out


def resolve_synonyms(extra_synonyms=None) -> list:
    merged = []
    seen = set()
    for entry in list(load_t3_synonyms()) + _normalize_synonyms(extra_synonyms):
        key = (entry["pattern"], entry["expansion"])
        if key in seen:
            continue
        seen.add(key)
        merged.append(entry)
    return merged


def compile_synonyms(entries) -> list:
    compiled = []
    for entry in _normalize_synonyms(entries):
        try:
            pattern = re.compile(entry["pattern"], re.IGNORECASE)
        except re.error:
            continue
        compiled.append((pattern, entry["expansion"]))
    return compiled


def _expand_with(text: str, compiled_synonyms: list) -> str:
    extra = []
    text = text or ""
    for pattern, expansion in EXPAND:
        if pattern.search(text):
            extra.append(expansion)
    for pattern, expansion in compiled_synonyms:
        if pattern.search(text):
            extra.append(expansion)
    return text + (" " + " ".join(extra) if extra else "")


def expand_query(text: str, extra_synonyms=None) -> str:
    compiled = compile_synonyms(resolve_synonyms(extra_synonyms))
    return _expand_with(text, compiled)


def code_label_pairs(var) -> list:
    pairs = []
    for item in (var.domain or {}).get("codes", []):
        code, label = str(item.get("code", "")), str(item.get("label", ""))
        if code:
            pairs.append((code, label))
    for code in (var.domain or {}).get("values", []):
        if not any(code == c for c, _ in pairs):
            pairs.append((str(code), ""))
    for lo, hi in (var.domain or {}).get("ranges", []):
        pairs.append((f"{lo}-{hi}", "range"))
    return pairs


def compress_codes(var, max_codes: int = 12) -> str:
    pairs = code_label_pairs(var)
    if not pairs:
        return ""
    rendered = []
    for code, label in pairs[:max_codes]:
        label = re.sub(r"\s+", " ", label).strip()
        if len(label) > 40:
            label = label[:38] + ".."
        rendered.append(f"{code}={label}" if label and label != "range" else code)
    text = " | ".join(rendered)
    if len(pairs) > max_codes:
        text += f" (+{len(pairs) - max_codes} codes omitted)"
    if len(text) > 420:
        text = text[:417] + "..."
    return text


class DictIndex:
    """Okapi BM25 over one chunk per variable. No dependencies, <20k chunks."""

    def __init__(self, variables: list, k1: float = 1.5, b: float = 0.75,
                 extra_synonyms=None):
        self.variables = variables
        self.k1, self.b = k1, b
        self.compiled_synonyms = compile_synonyms(
            resolve_synonyms(extra_synonyms))
        self.docs = [self._doc_text(v) for v in variables]
        self.tokens = [tokenize(d) for d in self.docs]
        self.lengths = [len(t) for t in self.tokens]
        self.avgdl = sum(self.lengths) / max(1, len(self.lengths))
        self.df = {}
        for tokens in self.tokens:
            for term in set(tokens):
                self.df[term] = self.df.get(term, 0) + 1

    @staticmethod
    def _doc_text(var) -> str:
        parts = [var.sql_name, var.name, var.label, var.description]
        parts.extend(var.aliases * 2)
        parts.extend(label for _, label in code_label_pairs(var)[:10])
        return " ".join(p for p in parts if p)

    def _idf(self, term: str) -> float:
        n = len(self.variables)
        df = self.df.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 10) -> list:
        terms = tokenize(_expand_with(query, self.compiled_synonyms))
        if not terms:
            return []
        scores = [0.0] * len(self.variables)
        for term in terms:
            idf = self._idf(term)
            if idf <= 0:
                continue
            for i, tokens in enumerate(self.tokens):
                tf = tokens.count(term)
                if not tf:
                    continue
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / max(0.1, self.avgdl))
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order[:k]:
            if scores[i] <= 0:
                break
            out.append({"score": round(scores[i], 4), "variable": self.variables[i]})
        return out


def _active_context_extra() -> dict:
    try:
        from ..tools.base import current_extra
        return current_extra()
    except Exception:
        return {}


def build_bundle(criteria: list, variables: list, dict_version: str = "",
                 dataset: str = "", budget_tokens: int = 1500,
                 per_criterion: int = 3, extra_synonyms=None) -> dict:
    """Select variables for the T3 bundle and render the prompt block."""
    extra = _active_context_extra()
    l3_overrides = extra.get("l3_overrides") if isinstance(
        extra.get("l3_overrides"), dict) else {}
    if extra_synonyms is None:
        if isinstance(l3_overrides.get("t3_synonyms"), (dict, list)):
            extra_synonyms = l3_overrides.get("t3_synonyms")
        elif extra.get("t3_synonyms") is not None:
            extra_synonyms = extra.get("t3_synonyms")
    params = l3_overrides.get("params") if isinstance(
        l3_overrides.get("params"), dict) else {}
    if "budget_tokens" in params:
        try:
            budget_tokens = int(params["budget_tokens"])
        except (TypeError, ValueError):
            pass
    index = DictIndex(variables, extra_synonyms=extra_synonyms)
    chosen = {}
    top_per_criterion = []
    for criterion in criteria:
        hits = index.search(criterion.get("text", ""), k=per_criterion)
        if not hits:
            continue
        top_per_criterion.append(hits[0]["variable"].sql_name)
        for rank, hit in enumerate(hits):
            var = hit["variable"]
            key = var.sql_name
            record = chosen.setdefault(key, {
                "score": 0.0, "rank": rank, "matched_criteria": [], "variable": var,
            })
            record["score"] = max(record["score"], hit["score"])
            record["rank"] = min(record["rank"], rank)
            if criterion["id"] not in record["matched_criteria"]:
                record["matched_criteria"].append(criterion["id"])

    ordered = sorted(chosen.values(), key=lambda r: (-r["score"], r["rank"]))
    rendered = []
    rendered_names = set()
    used_tokens = 0

    def _append(record):
        nonlocal used_tokens
        var = record["variable"]
        block = _render_variable(var)
        cost = max(1, len(block) // 4)
        used_tokens += cost
        rendered.append({
            "name": var.name,
            "sql_name": var.sql_name,
            "label": var.label,
            "dtype": var.dtype,
            "unit": var.unit,
            "domain_type": var.domain_type,
            "codes": compress_codes(var),
            "description": var.description[:280],
            "score": record["score"],
            "matched_criteria": record["matched_criteria"],
            "text": block,
        })
        rendered_names.add(var.sql_name)

    # Phase 1: reserve each criterion's Top-1 variable under the token budget.
    for name in top_per_criterion:
        if not name or name in rendered_names:
            continue
        record = chosen.get(name)
        if not record:
            continue
        block = _render_variable(record["variable"])
        cost = max(1, len(block) // 4)
        if used_tokens + cost <= budget_tokens or not rendered:
            _append(record)

    # Phase 2: fill any remaining budget by global score / rank.
    for record in ordered:
        var = record["variable"]
        if var.sql_name in rendered_names:
            continue
        block = _render_variable(var)
        cost = max(1, len(block) // 4)
        if used_tokens + cost > budget_tokens and rendered:
            continue
        _append(record)
    body = "\n\n".join(r["text"] for r in rendered)
    return {
        "dataset": dataset,
        "dict_version": dict_version,
        "criteria": criteria,
        "variables": rendered,
        "text": body,
        "tokens_est": used_tokens,
    }


def _render_variable(var) -> str:
    head = f"[{var.sql_name}] {var.label or var.name} ({var.dtype}"
    if var.unit:
        head += f", unit={var.unit}"
    head += ")"
    lines = [head]
    codes = compress_codes(var)
    if codes:
        lines.append("  codes: " + codes)
    if var.description:
        lines.append("  desc: " + var.description[:240])
    return "\n".join(lines)
