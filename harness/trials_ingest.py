"""Ingest ClinicalTrials.gov v2 JSON records into SQLite FTS5.

Pure standard library: sqlite3, json, re, pathlib. Each ``NCT*.json`` file in
the source directory is one CTG v2 study record. The ingest joins arm groups
with their interventions so the SQLite backend exposes readable comparison
arms and classifies their clinical modality for TTE emulability reranking.
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path

_GENERIC_ARM = re.compile(
    r"^(?:(?:arm|group|cohort)\s*[0-9a-zA-Z]?|"
    r"(?:experimental|control|active comparator|placebo|standard of care)"
    r"\s*(?:arm|group)?)$",
    re.IGNORECASE,
)
_SMALL_AGE_UNITS = re.compile(r"\b(month|months|day|days|week|weeks)\b", re.IGNORECASE)
_YEAR_UNITS = re.compile(r"\b(year|years)\b", re.IGNORECASE)
_INTEGER = re.compile(r"-?\d+")

_SCHEMA = """
CREATE TABLE trials (
    nct_id TEXT PRIMARY KEY,
    title TEXT,
    summary TEXT,
    conditions_json TEXT,
    interventions_json TEXT,
    arms_json TEXT,
    arm_count INTEGER,
    intervention_types_json TEXT,
    phases_json TEXT,
    enrollment INTEGER,
    min_age INTEGER,
    primary_outcome TEXT,
    study_type TEXT
);
CREATE VIRTUAL TABLE trials_fts USING fts5(
    nct_id UNINDEXED,
    title,
    conditions,
    interventions,
    summary,
    keywords,
    tokenize='porter unicode61'
);
"""


def _clean_text(value) -> str:
    return " ".join(str(value or "").split())


def _truncate(text, limit: int) -> str:
    value = _clean_text(text)
    if len(value) <= limit:
        return value
    cut = value[:limit]
    space = cut.rfind(" ")
    if space > limit * 0.5:
        cut = cut[:space]
    return cut.rstrip(" ,;:-") + "..."


def _str_list(value) -> list:
    if not isinstance(value, list):
        return []
    out = []
    for item in value:
        if item is None:
            continue
        text = str(item).strip()
        if text and text not in out:
            out.append(text)
    return out


def _parse_min_age(value, default: int = 18) -> int:
    """Parse CTG minimumAge (e.g. '18 Years') into whole years.

    Missing values default to 18; Months/Days/Weeks (infant cohorts) map to 0
    because the synthetic extract has no finer granularity.
    """
    if value is None:
        return default
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        amount = int(value)
        return amount if amount >= 0 else default
    text = _clean_text(value)
    if not text:
        return default
    match = _INTEGER.search(text)
    if not match:
        return default
    amount = int(match.group(0))
    if amount < 0:
        return default
    if _SMALL_AGE_UNITS.search(text):
        return 0
    if _YEAR_UNITS.search(text):
        return amount
    return amount


def _classify_modality(name: str, description: str = "", types=None) -> str:
    text = f"{name or ''} {description or ''}".lower()
    types_upper = {str(t).strip().upper() for t in (types or []) if str(t).strip()}
    if "mastectomy" in text:
        return "mastectomy"
    if any(keyword in text for keyword in (
            "breast-conserving", "breast conserving", "lumpectomy", "bcs",
            "partial mastectomy")):
        return "bcs"
    type_map = [
        ("DRUG", "drug"),
        ("RADIATION", "radiation"),
        ("BIOLOGICAL", "biological"),
        ("DEVICE", "device"),
        ("BEHAVIORAL", "behavioral"),
        ("SURGERY", "surgery"),
    ]
    for ctype, modality in type_map:
        if ctype in types_upper:
            return modality
    keyword_rules = [
        ("surgery", ("surgery", "surgical", "resection", "excision", "operation",
                     "transplant")),
        ("radiation", ("radiation", "radiotherapy", "brachytherapy", "sbrt", "imrt")),
        ("drug", ("chemotherapy", "chemo", "tamoxifen", "aromatase",
                  "endocrine therapy", "hormone therapy")),
        ("biological", ("immunotherapy", "vaccine", "antibody", "cell therapy",
                        "monoclonal")),
        ("behavioral", ("behavioral", "behavioural", "counseling", "counselling",
                        "exercise", "lifestyle", "diet", "education", "psychosocial",
                        "support")),
        ("device", ("device", "stent", "implant", "catheter", "monitor")),
        ("procedure", ("procedure", "biopsy", "ablation", "injection",
                       "catheterization")),
    ]
    for modality, words in keyword_rules:
        if any(word in text for word in words):
            return modality
    if "PROCEDURE" in types_upper:
        return "procedure"
    return "other"


def _arm_matches(label: str, arm_names: list, intervention: dict) -> bool:
    labels = {str(item).strip().casefold()
              for item in intervention.get("armGroupLabels") or []
              if str(item).strip()}
    if label and label.casefold() in labels:
        return True
    name = intervention.get("name") or ""
    itype = intervention.get("type") or ""
    if not name:
        return False
    candidates = {name.casefold()}
    if itype:
        candidates.add(f"{itype}: {name}".casefold())
        candidates.add(f"{itype.lower()}: {name.lower()}".casefold())
    name_folded = name.casefold()
    for raw in arm_names or []:
        token = str(raw).strip().casefold()
        if not token:
            continue
        if token in candidates or token.endswith(": " + name_folded):
            return True
    return False


def _extract_record(data: dict, stem: str) -> dict:
    protocol = data.get("protocolSection")
    if not isinstance(protocol, dict):
        protocol = {}
    ident = protocol.get("identificationModule")
    ident = ident if isinstance(ident, dict) else {}
    desc = protocol.get("descriptionModule")
    desc = desc if isinstance(desc, dict) else {}
    cond = protocol.get("conditionsModule")
    cond = cond if isinstance(cond, dict) else {}
    design = protocol.get("designModule")
    design = design if isinstance(design, dict) else {}
    elig = protocol.get("eligibilityModule")
    elig = elig if isinstance(elig, dict) else {}
    outcomes = protocol.get("outcomesModule")
    outcomes = outcomes if isinstance(outcomes, dict) else {}
    arms_module = protocol.get("armsInterventionsModule")
    arms_module = arms_module if isinstance(arms_module, dict) else {}

    nct_id = _clean_text(ident.get("nctId")) or stem
    title = _clean_text(ident.get("briefTitle") or ident.get("officialTitle"))
    summary = _truncate(desc.get("briefSummary"), 1200)
    conditions = _str_list(cond.get("conditions"))
    keywords = _str_list(cond.get("keywords"))
    study_type = _clean_text(design.get("studyType"))
    phases = _str_list(design.get("phases"))
    enrollment = 0
    enrollment_info = design.get("enrollmentInfo")
    if isinstance(enrollment_info, dict):
        try:
            enrollment = int(enrollment_info.get("count") or 0)
        except (TypeError, ValueError):
            enrollment = 0
    min_age = _parse_min_age(elig.get("minimumAge"))
    primary_outcome = ""
    primary_list = outcomes.get("primaryOutcomes")
    if isinstance(primary_list, list) and primary_list:
        first = primary_list[0]
        if isinstance(first, dict):
            primary_outcome = _clean_text(first.get("measure"))
        elif first:
            primary_outcome = _clean_text(first)

    interventions = []
    raw_interventions = arms_module.get("interventions")
    if isinstance(raw_interventions, list):
        for item in raw_interventions:
            if not isinstance(item, dict):
                continue
            name = _clean_text(item.get("name"))
            if not name:
                continue
            interventions.append({
                "name": name,
                "type": _clean_text(item.get("type")),
                "description": _clean_text(item.get("description")),
                "armGroupLabels": _str_list(item.get("armGroupLabels")),
            })
    intervention_types = sorted({
        item["type"].upper() for item in interventions if item["type"]
    })

    arms = []
    raw_arms = arms_module.get("armGroups")
    if isinstance(raw_arms, list):
        for position, arm in enumerate(raw_arms):
            if not isinstance(arm, dict):
                continue
            label = _clean_text(arm.get("label"))
            arm_description = _clean_text(arm.get("description"))
            arm_names = _str_list(arm.get("interventionNames"))
            linked = [
                item for item in interventions
                if _arm_matches(label, arm_names, item)
            ]
            linked_names = [item["name"] for item in linked]
            generic = not label or bool(_GENERIC_ARM.match(label))
            display = label
            if generic and linked_names:
                display = (f"{label}: {', '.join(linked_names)}"
                           if label else ", ".join(linked_names))
            if not display:
                display = f"Arm {position + 1}"
            description_parts = []
            if arm_description:
                description_parts.append(arm_description)
            for item in linked:
                detail = item.get("description") or ""
                if detail and detail not in description_parts:
                    description_parts.append(detail)
            description = _truncate("; ".join(description_parts), 600)
            linked_types = [item.get("type") for item in linked if item.get("type")]
            modality = _classify_modality(display, description, linked_types)
            arms.append({
                "name": display,
                "description": description,
                "modality": modality,
                "age_floor": min_age,
            })
    if not arms:
        for item in interventions:
            description = _truncate(item["description"], 600)
            arms.append({
                "name": item["name"],
                "description": description,
                "modality": _classify_modality(
                    item["name"], item["description"], [item["type"]]),
                "age_floor": min_age,
            })

    intervention_names = []
    for item in interventions:
        if item["name"] not in intervention_names:
            intervention_names.append(item["name"])
    fts_interventions = " ".join(intervention_names + intervention_types)

    return {
        "nct_id": nct_id,
        "title": title,
        "summary": summary,
        "conditions": conditions,
        "keywords": keywords,
        "interventions": intervention_names,
        "arms": arms,
        "arm_count": len(arms),
        "intervention_types": intervention_types,
        "phases": phases,
        "enrollment": enrollment,
        "min_age": min_age,
        "primary_outcome": primary_outcome,
        "study_type": study_type,
        "fts_interventions": fts_interventions,
    }


def ingest_ctg_dir(src_dir: str, out_db: str, limit: int = 0) -> dict:
    """Ingest ``NCT*.json`` CTG v2 records under ``src_dir`` into ``out_db``."""
    started = time.perf_counter()
    src = Path(src_dir)
    out_path = Path(out_db)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("NCT*.json")) if src.exists() else []
    if limit and int(limit) > 0:
        files = files[:int(limit)]

    temp_path = out_path.with_name(out_path.name + ".tmp")
    try:
        if temp_path.exists():
            temp_path.unlink()
    except OSError:
        pass

    rows = []
    seen_ids = set()
    skipped = 0
    conn = sqlite3.connect(str(temp_path))
    try:
        conn.executescript(_SCHEMA)
        for path in files:
            try:
                with path.open("r", encoding="utf-8-sig") as handle:
                    data = json.load(handle)
                if not isinstance(data, dict):
                    skipped += 1
                    continue
                record = _extract_record(data, path.stem)
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                skipped += 1
                continue
            if record["nct_id"] in seen_ids:
                skipped += 1
                continue
            seen_ids.add(record["nct_id"])
            rows.append(record)
        conn.executemany(
            "INSERT INTO trials (nct_id, title, summary, conditions_json, "
            "interventions_json, arms_json, arm_count, intervention_types_json, "
            "phases_json, enrollment, min_age, primary_outcome, study_type) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    row["nct_id"],
                    row["title"],
                    row["summary"],
                    json.dumps(row["conditions"], ensure_ascii=False),
                    json.dumps(row["interventions"], ensure_ascii=False),
                    json.dumps(row["arms"], ensure_ascii=False),
                    row["arm_count"],
                    json.dumps(row["intervention_types"], ensure_ascii=False),
                    json.dumps(row["phases"], ensure_ascii=False),
                    row["enrollment"],
                    row["min_age"],
                    row["primary_outcome"],
                    row["study_type"],
                )
                for row in rows
            ],
        )
        conn.executemany(
            "INSERT INTO trials_fts (nct_id, title, conditions, interventions, "
            "summary, keywords) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    row["nct_id"],
                    row["title"],
                    " ".join(row["conditions"]),
                    row["fts_interventions"],
                    row["summary"],
                    " ".join(row["keywords"]),
                )
                for row in rows
            ],
        )
        conn.commit()
        indexed = len(rows)
    except Exception:
        try:
            conn.close()
        except Exception:
            pass
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise
    else:
        conn.close()
        try:
            temp_path.replace(out_path)
        except Exception:
            try:
                temp_path.unlink()
            except OSError:
                pass
            raise

    elapsed_s = round(time.perf_counter() - started, 3)
    return {
        "total_files": len(files),
        "indexed": indexed,
        "skipped": skipped,
        "out_db": str(out_path),
        "elapsed_s": elapsed_s,
    }
