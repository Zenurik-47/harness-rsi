"""Build disjoint L3 splits from standard.jsonl or curated SEER comparisons."""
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

NON_CLINICAL_RE = re.compile(
    r"\b(?:behaviou?ral\w*|apps?|mobile applications?|smartphone\w*|vr|virtual reality|"
    r"educat\w*|surveys?|wrist[- ](?:ganglion[- ])?cysts?|ipads?|questionnaires?)\b",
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
    return bool(ONCOLOGY_RE.search(" ".join(parts))) and not NON_CLINICAL_RE.search(
        " ".join(parts + treatments))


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


# Each site has three independent comparisons. Use recorded treatment and
# sequence fields, avoiding drug-specific exposure and inferred negative codes.
_SEER_TASKS = {
    "Breast": [
        ("early-stage breast cancer", "surgery followed by beam radiation", "surgery followed by brachytherapy"),
        ("localized breast cancer", "breast surgery followed by radiation", "breast surgery followed by systemic therapy"),
        ("stage III breast cancer", "systemic therapy before breast surgery", "systemic therapy after breast surgery"),
    ],
    "Non-Small Cell Lung Cancer": [
        ("stage I non-small cell lung cancer", "lung resection", "beam radiation"),
        ("localized non-small cell lung cancer", "local tumor destruction", "beam radiation"),
        ("stage III non-small cell lung cancer", "chemotherapy with radiation", "chemotherapy with surgery"),
    ],
    "Prostate": [
        ("localized prostate cancer", "prostatectomy", "beam radiation"),
        ("stage II prostate cancer", "brachytherapy", "beam radiation"),
        ("regional prostate cancer", "prostatectomy followed by radiation", "combined external and internal radiation"),
    ],
    "Colorectal": [
        ("stage III colon adenocarcinoma", "systemic therapy before colectomy", "systemic therapy after colectomy"),
        ("stage II rectal cancer", "radiation before surgery", "radiation after surgery"),
        ("localized rectal adenocarcinoma", "local excision", "rectal resection"),
    ],
    "Pancreatic/Gastric": [
        ("regional pancreatic adenocarcinoma", "systemic therapy before pancreatic resection", "systemic therapy after pancreatic resection"),
        ("localized gastric cancer", "local gastric tumor destruction", "gastric resection"),
        ("stage III gastric adenocarcinoma", "radiation before gastrectomy", "radiation after gastrectomy"),
    ],
    "Renal/Melanoma": [
        ("localized renal cell carcinoma", "local tumor destruction", "renal resection"),
        ("regional renal cell carcinoma", "systemic therapy before nephrectomy", "systemic therapy after nephrectomy"),
        ("regional cutaneous melanoma", "systemic therapy before melanoma surgery", "systemic therapy after melanoma surgery"),
    ],
}


def build_seer_oncology_split(out_path, per_split=6, seed=42):
    if int(per_split) != len(_SEER_TASKS):
        raise ValueError("seer-oncology requires --per-split 6 (one task per site)")
    rng = random.Random(int(seed))
    groups = {name: [] for name in ("selftest", "dev", "holdout")}
    for site_index, (site, comparisons) in enumerate(_SEER_TASKS.items()):
        order = list(enumerate(comparisons))
        rng.shuffle(order)
        for group, (index, (disease, arm_a, arm_b)) in zip(groups.values(), order):
            outcome = "cancer-specific" if index == 1 else "overall"
            group.append({
                "source_index": 3 * site_index + index,
                "site": site,
                "disease": disease,
                "treatments": [arm_a, arm_b],
                "question": (f"Among patients with {disease}, how does {arm_a} compare "
                             f"with {arm_b} for {outcome} survival at 24 months?"),
                "is_oncology": True,
            })
    return _write_manifest(groups, "seer-oncology", out_path, int(per_split), seed)


def build_split_manifest(src_jsonl: str, out_path: str,
                         per_split: int = 6, seed: int = 42, mode="standard") -> dict:
    if mode == "seer-oncology":
        return build_seer_oncology_split(out_path, per_split, seed)
    if mode != "standard":
        raise ValueError(f"unknown split mode: {mode}")
    if not src_jsonl:
        raise ValueError("--src is required in standard mode")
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

    return _write_manifest(split_items, src_jsonl, out_path, per_split, seed)


def _write_manifest(split_items, source, out_path, per_split, seed):
    prefixes = {"selftest": "st", "dev": "dev", "holdout": "ho"}
    splits = {}
    for name in split_items:
        tasks = []
        for number, item in enumerate(split_items[name], start=1):
            tasks.append({
                "task_id": f"l3_{prefixes[name]}_{number:02d}",
                "scenario": "L3",
                **({"site": item["site"]} if "site" in item else {}),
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
        "source": str(source),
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
