"""Offline dictionary ingestion: SEER PDF -> variables; CSV/JSON uploads.

The PDF parser is deliberately tolerant: SEER's field-description pages mix
uppercase headings, wrapped descriptions, code tables with ranges ('002-988')
and prose footnotes inside the table. We only claim a variable when we have a
title plus a SAS variable name; everything else becomes a warning.
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
from pathlib import Path

from .model import Dictionary, Variable
from .normalize import apply_overrides, normalize_name

TITLE_MIN_UPPER = 0.8
CODE_ROW = re.compile(r"^\s*(\d{1,4}(?:\s*-\s*\d{1,4})?)\s{2,}(\S.*)$")
SOLO_CODE = re.compile(r"^\s*(\d{1,4})\s*$")
CODE_HEADER = re.compile(r"^\s*Code\s+Description\s*$", re.IGNORECASE)
NAACCR = "NAACCR Item #:"
SAS_NAME = "SAS Variable Name:"
CONTINUED_FROM = re.compile(r"\(\s*Continued from .*?\)", re.IGNORECASE)
CONTINUED_NEXT = re.compile(r"\(\s*Continued on next page\s*\)", re.IGNORECASE)
SKIP_PREFIXES = (
    "naaccr", "sas variable", "research", "field description", "code",
    "note:", "general coding structure", "allowable values", "yyyy",
)


def extract_text(path: str) -> str:
    """PDF -> layout text; plain text passes through."""
    suffix = Path(path).suffix.lower()
    if suffix != ".pdf":
        return Path(path).read_text(encoding="utf-8", errors="replace")
    try:
        proc = subprocess.run(
            ["pdftotext", "-layout", str(path), "-"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=True,
        )
        return proc.stdout
    except (OSError, subprocess.CalledProcessError) as exc:  # pragma: no cover - env fallback
        try:
            import fitz  # type: ignore
        except ImportError:
            raise RuntimeError(f"pdftotext failed and PyMuPDF missing: {exc}") from exc
        doc = fitz.open(path)
        return "\n".join(page.get_text("text") for page in doc)


def _is_title(text: str) -> bool:
    s = text.strip()
    if len(s) < 3 or s[0].isdigit():
        return False
    lowered = s.lower()
    if any(lowered.startswith(p) for p in SKIP_PREFIXES):
        return False
    letters = [c for c in s if c.isalpha()]
    if len(letters) < 3:
        return False
    upper = sum(1 for c in letters if c.isupper()) / len(letters)
    return upper >= TITLE_MIN_UPPER


def _looks_like_code_row(text: str) -> bool:
    return bool(CODE_ROW.match(text)) or bool(SOLO_CODE.match(text))


def _clean(text: str) -> str:
    text = CONTINUED_FROM.sub(" ", text)
    text = CONTINUED_NEXT.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def _codes_to_domain(entries: list) -> dict:
    values, ranges = [], []
    for code, desc in entries:
        code = code.replace(" ", "")
        if "-" in code:
            lo, hi = code.split("-", 1)
            try:
                ranges.append([int(lo), int(hi)])
                continue
            except ValueError:
                values.append(code)
                continue
        values.append(code)
    if values and ranges:
        kind = "mixed"
    elif ranges:
        kind = "numeric"
    elif values:
        kind = "categorical"
    else:
        kind = "unknown"
    return {"type": kind, "values": values, "ranges": ranges, "codes": [
        {"code": c, "label": d} for c, d in entries
    ]}


def parse_seer_text(text: str, source: str = "SEER.pdf", dict_version: str = "seer@1") -> Dictionary:
    lines = text.replace("\r", "").split("\n")
    pages = []
    page = 1
    for raw in lines:
        piece = raw
        if "\f" in piece:
            parts = piece.split("\f")
            page += piece.count("\f")
            piece = parts[-1]
        pages.append((piece, page))

    def heading_at(idx: int) -> bool:
        if idx >= len(pages) or not _is_title(pages[idx][0]):
            return False
        j = idx + 1
        while j < len(pages) and j <= idx + 4:
            nxt = pages[j][0].strip()
            if nxt.startswith(NAACCR):
                return True
            if nxt and not _is_title(nxt) and not nxt.startswith("("):
                return False
            j += 1
        return False

    dictionary = Dictionary(dataset="seer_research", source=source, dict_version=dict_version)
    current = None
    mode = "idle"
    title = None
    title_page = None
    sas_name = None
    desc_lines = []
    code_entries = []
    var_page = None
    var_line = None
    started = False

    def flush() -> None:
        nonlocal current, desc_lines, code_entries, sas_name
        if current is None:
            desc_lines, code_entries, sas_name = [], [], None
            return
        desc = _clean(" ".join(desc_lines))
        domain = _codes_to_domain(code_entries)
        current.description = desc
        current.domain = domain
        current.dtype = "categorical" if domain["type"] == "categorical" else (
            "numeric" if domain["type"] in ("numeric", "mixed") else "text"
        )
        if domain["type"] == "unknown":
            lowered = desc.lower()
            if any(w in lowered for w in ("year", "month", "age in years", "number of")):
                current.dtype = "numeric"
        current.confidence = 0.9 if domain["type"] != "unknown" else 0.6
        desc_lines, code_entries, sas_name = [], [], None
        current = None

    for idx, (line, page_no) in enumerate(pages):
        s = line.strip()
        if not s:
            continue
        if s.startswith("FIELD DESCRIPTIONS"):
            continue
        if s.startswith(NAACCR):
            flush()
            mode = "meta"
            var_page, var_line = page_no, idx + 1
            sas_name = None
            continue
        if _is_title(s) and heading_at(idx):
            flush()
            mode = "idle"
            title = s
            title_page = page_no
            continue
        if mode == "meta" and s.startswith(SAS_NAME):
            name = s.split(":", 1)[1].strip()
            if name and name.upper() != "N/A":
                sas_name = name
                current = Variable(
                    name=name,
                    sql_name=normalize_name(name),
                    label=title or name,
                    provenance={"file": source, "page": var_page, "line": var_line},
                )
                dictionary.variables.append(current)
                mode = "body"
            else:
                mode = "skip"
            continue
        if current is None:
            continue
        if s.startswith("Field Description:"):
            mode = "desc"
            desc_lines = [s.split(":", 1)[1].strip()]
            continue
        if CODE_HEADER.match(s):
            mode = "codes"
            continue
        if mode == "desc":
            desc_lines.append(s)
            continue
        if mode == "codes":
            match = CODE_ROW.match(s)
            if match:
                code_entries.append([match.group(1).strip(), match.group(2).strip()])
                continue
            solo = SOLO_CODE.match(s)
            if solo:
                code_entries.append([solo.group(1).strip(), ""])
                continue
            if s.startswith("General Coding Structure"):
                continue
            if code_entries:
                code_entries[-1][1] = (code_entries[-1][1] + " " + s).strip()
            continue
    flush()
    dictionary.variables = apply_overrides(dictionary.variables)
    if len(dictionary.variables) < 150:
        dictionary.warnings.append(
            f"only {len(dictionary.variables)} variables parsed; expected ~175"
        )
    return dictionary


def _parse_code_cell(cell: str) -> list:
    entries = []
    for chunk in re.split(r"[;\n]", cell or ""):
        chunk = chunk.strip()
        if not chunk:
            continue
        match = re.match(r"^([A-Za-z0-9_.\-]+)\s*[=:]\s*(.+)$", chunk)
        if match:
            entries.append([match.group(1), match.group(2)])
    return entries


def ingest_csv(path: str, dict_version: str = "") -> Dictionary:
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError("empty CSV")
    columns = [c.lower().strip() for c in rows[0].keys()]
    name_key = next((c for c in rows[0] if c.lower().strip() in
                     ("name", "variable", "variable_name", "sas_variable_name", "column", "field")), None)
    if name_key is None:
        raise ValueError("CSV needs one of: name, variable, variable_name, sas_variable_name, column, field")
    lower_map = {c.lower().strip(): c for c in rows[0] if c}
    label_key = lower_map.get("label") or lower_map.get("title") or lower_map.get("description")
    codes_key = lower_map.get("codes") or lower_map.get("code_list")
    type_key = lower_map.get("type") or lower_map.get("dtype")

    dictionary = Dictionary(dataset=Path(path).stem, source=Path(path).name, dict_version=dict_version)
    for row in rows:
        raw_name = (row.get(name_key) or "").strip()
        if not raw_name:
            continue
        var = Variable(
            name=raw_name,
            sql_name=normalize_name(raw_name),
            label=(row.get(label_key) or raw_name).strip() if label_key else raw_name,
            dtype=(row.get(type_key) or "text").strip().lower() if type_key else "text",
            provenance={"file": Path(path).name, "row": rows.index(row) + 2},
            confidence=0.7,
        )
        entries = _parse_code_cell(row.get(codes_key, "")) if codes_key else []
        if entries:
            var.domain = _codes_to_domain(entries)
            var.dtype = "categorical" if var.domain["type"] == "categorical" else var.dtype
        dictionary.variables.append(var)
    dictionary.variables = apply_overrides(dictionary.variables)
    return dictionary


def ingest_json(path: str, dict_version: str = "") -> Dictionary:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        items = raw.get("variables", [])
        dataset = raw.get("dataset", Path(path).stem)
    else:
        items, dataset = raw, Path(path).stem
    dictionary = Dictionary(dataset=dataset, source=Path(path).name, dict_version=dict_version)
    for item in items:
        if isinstance(item, str):
            item = {"name": item}
        dictionary.variables.append(Variable.from_dict(item))
    dictionary.variables = apply_overrides(dictionary.variables)
    return dictionary


def ingest_file(path: str, dict_version: str = "") -> Dictionary:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        text = extract_text(path)
        return parse_seer_text(text, source=Path(path).name,
                               dict_version=dict_version or "seer@1")
    if suffix in (".csv", ".tsv"):
        return ingest_csv(path, dict_version=dict_version)
    if suffix == ".json":
        return ingest_json(path, dict_version=dict_version)
    if suffix in (".txt", ".md"):
        return parse_seer_text(Path(path).read_text(encoding="utf-8", errors="replace"),
                               source=Path(path).name, dict_version=dict_version or "text@1")
    raise ValueError(f"unsupported dictionary file: {path}")
