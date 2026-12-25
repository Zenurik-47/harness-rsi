"""Build a disjoint selftest/dev/holdout split manifest from standard.jsonl.

Only ``standard.jsonl`` (held-out test items) is used as the source.  Trials
with at least two treatment arms are eligible; two-arm oncology trials are
prioritised so the default 6/6/6 smoke split is 100% oncology.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

ONCOLOGY_RE = re.compile(
    r"\b(?:cancer|carcinoma|tumou?r|lymphoma|leukemia|melanoma|sarcoma|"
    r"myeloma|glioma|oncology|neoplasm|adenocarcinoma|malignant)\w*\b",
    re.IGNORECASE,
)

_SENTENCE_TRIM_RE = re.compile(
    r"\s+(?:compared\b|versus\b|vs\.?\b|receiving\b|undergoing\b|who\b|"
    r"that\b|which\b|treated\b|randomi[sz]ed\b|were\b|are\b|is\b|"
    r"to\s+(?:evaluate|assess|compare)\b)",
    re.IGNORECASE,
)

_PATIENT_PATTERNS = [
    re.compile(
        r"(?:patients|participants|subjects|women|men|adults|children|"
        r"adolescents|infants|individuals)\s+"
        r"(?:with|who\s+have|having|diagnosed\s+with|suffering\s+from)\s+"
        r"([^.;:\n]+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:diagnosed\s+with|suffering\s+from|treatment\s+of|"
        r"for\s+patients\s+with|in\s+patients\s+with)\s+([^.;:\n]+)",
        re.IGNORECASE,
    ),
]

_ONCOLOGY_PHRASE_RE = re.compile(
    r"((?:[A-Za-z0-9][A-Za-z0-9\-/]*\s+){0,4}"
    r"(?:cancer|carcinoma|tumou?r|lymphoma|leukemia|melanoma|sarcoma|"
    r"myeloma|glioma|oncology|neoplasm|adenocarcinoma|malignant))",
    re.IGNORECASE,
)

_LEADING_STOP = {
    "the", "a", "an", "of", "for", "in", "with", "to", "and", "or", "by",
    "on", "from", "patients", "patient", "who", "that", "this", "these",
    "those", "among", "between", "versus", "vs", "into", "at", "as",
}
_TRAILING_STOP = {
    "the", "a", "an", "of", "for", "in", "with", "to", "and", "or", "by",
    "on", "from", "who", "that", "which", "at", "as", "is", "are", "were",
}


def _clean_text(value) -> str:
    return " ".join(str(value or "").split())


def _parse_output(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[A-Za-z0-9_+-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except (ValueError, json.JSONDecodeError):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return {}
        try:
            value = json.loads(text[start:end + 1])
        except (ValueError, json.JSONDecodeError):
            return {}
    return value if isinstance(value, dict) else {}


_PLACEHOLDER_TREATMENTS = {"", "n/a", "na", "none", "null", "unknown", "not applicable", "-", "--"}


def _extract_treatments(protocol: dict) -> list:
    raw = protocol.get("treatments")
    if not isinstance(raw, list):
        return []
    out = []
    for item in raw:
        if isinstance(item, dict):
            name = item.get("treatment") or item.get("name") or item.get("group")
            if _clean_text(name).lower() in _PLACEHOLDER_TREATMENTS:
                name = item.get("group") or item.get("name") or ""
        else:
            name = item
        name = _clean_text(name)
        if name and name.lower() not in _PLACEHOLDER_TREATMENTS:
            out.append(name)
    return out


def _trim_disease(text: str, max_words: int = 10) -> str:
    phrase = _clean_text(text)
    phrase = _SENTENCE_TRIM_RE.split(phrase, maxsplit=1)[0]
    phrase = phrase.strip(" ,;:-()[]{}\"'")
    words = phrase.split()
    while words and words[0].lower().strip(".,;:") in _LEADING_STOP:
        words.pop(0)
    while words and words[-1].lower().strip(".,;:") in _TRAILING_STOP:
        words.pop()
    if len(words) > max_words:
        words = words[:max_words]
    return " ".join(words).strip(" ,;:-()[]{}\"'")


def extract_disease(question: str, protocol_question: str = "") -> str:
    """Extract a concise disease phrase from the input or protocol question."""
    sources = [_clean_text(question), _clean_text(protocol_question)]
    for source in sources:
        if not source:
            continue
        for pattern in _PATIENT_PATTERNS:
            match = pattern.search(source)
            if match:
                candidate = _trim_disease(match.group(1))
                if candidate:
                    return candidate
    for source in sources:
        if not source:
            continue
        match = _ONCOLOGY_PHRASE_RE.search(source)
        if match:
            candidate = _trim_disease(match.group(1))
            if candidate:
                return candidate
    for source in sources:
        if source:
            candidate = _trim_disease(source)
            if candidate:
                return candidate[:120]
    return "unspecified disease"


def _is_oncology(question: str, protocol: dict, treatments: list) -> bool:
    parts = [
        question or "",
        str(protocol.get("question") or ""),
    ]
    return bool(ONCOLOGY_RE.search(" ".join(parts)))


def _load_candidates(src_path: Path) -> list:
    candidates = []
    with open(src_path, "r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except (ValueError, json.JSONDecodeError):
                continue
            if not isinstance(raw, dict):
                continue
            question = str(raw.get("input") or "").strip()
            protocol = _parse_output(raw.get("output"))
            treatments = _extract_treatments(protocol)
            if len(treatments) < 2:
                continue
            if not question:
                continue
            protocol_question = _clean_text(protocol.get("question"))
            disease = extract_disease(question, protocol_question)
            oncology = _is_oncology(question, protocol, treatments)
            candidates.append({
                "source_index": index,
                "question": question,
                "protocol_question": protocol_question,
                "disease": disease,
                "treatments": treatments,
                "is_oncology": oncology,
            })
    return candidates


def _dedupe_candidates(candidates: list) -> list:
    seen_questions = set()
    seen_indices = set()
    out = []
    for item in candidates:
        index = item.get("source_index")
        question = " ".join(str(item.get("question") or "").casefold().split())
        if index in seen_indices or question in seen_questions:
            continue
        seen_indices.add(index)
        seen_questions.add(question)
        out.append(item)
    return out


def build_split_manifest(src_jsonl: str, out_path: str,
                         per_split: int = 6, seed: int = 42) -> dict:
    """Build a disjoint train/dev/holdout manifest anchored on standard.jsonl."""
    per_split = int(per_split)
    if per_split < 1:
        raise ValueError("per_split must be >= 1")
    src_path = Path(src_jsonl)
    if not src_path.exists():
        raise FileNotFoundError(f"source jsonl not found: {src_path}")
    candidates = _dedupe_candidates(_load_candidates(src_path))
    oncology = [item for item in candidates if item.get("is_oncology")]
    other = [item for item in candidates if not item.get("is_oncology")]
    rng = random.Random(int(seed))
    rng.shuffle(oncology)
    rng.shuffle(other)
    wanted = 3 * per_split
    if len(oncology) >= wanted:
        selected = oncology[:wanted]
    else:
        remaining = wanted - len(oncology)
        if len(other) < remaining:
            raise ValueError(
                f"not enough 2-arm candidates: need {wanted}, "
                f"have {len(oncology) + len(other)}"
            )
        selected = oncology + other[:remaining]

    split_names = ["selftest", "dev", "holdout"]
    split_items = {name: [] for name in split_names}
    for offset, item in enumerate(selected):
        split_items[split_names[offset % 3]].append(item)

    prefixes = {"selftest": "st", "dev": "dev", "holdout": "ho"}
    splits = {}
    for name in split_names:
        tasks = []
        for number, item in enumerate(split_items[name], start=1):
            tasks.append({
                "task_id": f"l3_{prefixes[name]}_{number:02d}",
                "scenario": "L3",
                "disease": item["disease"],
                "treatments": list(item["treatments"]),
                "question": item["question"],
                "criteria": [],
                "exclude_nct_ids": [],
                "source_index": item["source_index"],
                "is_oncology": bool(item["is_oncology"]),
            })
        splits[name] = tasks

    payload = {
        "version": "1.0",
        "source": str(src_jsonl),
        "seed": int(seed),
        "per_split": per_split,
        "splits": splits,
    }
    canonical = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    manifest_sha256 = hashlib.sha256(canonical).hexdigest()
    manifest = dict(payload)
    manifest["manifest_sha256"] = manifest_sha256

    destination = Path(out_path)
    if destination.parent and str(destination.parent) not in ("", "."):
        destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest
