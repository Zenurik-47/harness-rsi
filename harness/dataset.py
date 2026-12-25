"""Synthetic seer_base for V2. Golden has 12 eligible rows out of 200.
Dynamic combines common clinical profiles with diverse boundary cases.
Neither mode uses patient data.
"""
from __future__ import annotations

import random
import re
import sqlite3

GOLDEN = 12
TOTAL = 200
DYNAMIC_TOTAL = 2000
CLINICAL_CORE = 500

_CORE_VALUES = {
    "behavior_code_icd_o_3": ["3"],
    "diagnostic_confirmation": ["1"],
    "sequence_number": ["00"],
    "monthsfromdiagnosisto_treatment": range(7),
    "year_of_diagnosis": range(2005, 2021),
    "survival_months": range(12, 61),
    "rx_summ_surg_prim_site_1998": ["020", "021", "022", "040"],
    "primary_site": ["C509", "C349", "C619", "C189", "C209", "C250", "C169", "C649", "C449"],
    "histologic_type_icd_o_3": ["8500", "8140", "8310", "8720"],
    "combined_summary_stage_2004": ["1", "2", "3", "4"],
    "derivedajccstagegroup7thed2010": ["100", "200", "300", "310"],
    "radiation_recode": ["1", "2", "3", "4"],
    "radiation_sequence_with_surgery": ["2", "3", "4"],
    "rx_summ_systemic_sur_seq_2007": ["2", "3", "4"],
}

SURGERY_CODES = ["020", "021", "022"]
EOD_CODES = ["10", "20", "30", "40"]

_DYNAMIC_NUMERIC_OVERRIDES = {
    "survival_months": [0, 1, 6, 12, 24, 60, 120, 9998],
    "age_at_diagnosis": list(range(40, 86)) + list(range(25, 40)),
    "monthsfromdiagnosisto_treatment": list(range(0, 25)),
    "year_of_diagnosis": list(range(1998, 2023)),
    "tumor_size_summary_2016": list(range(15, 121)) + list(range(5, 15)),
}

_DYNAMIC_CATEGORICAL_OVERRIDES = {
    "sex": ["2", "1", "9"],
    "behavior_code_icd_o_3": ["3", "2", "1", "0"],
    "rx_summ_surg_prim_site_1998": [
        "020", "021", "022", "030", "040", "00", "90", "98", "99", "126",
    ],
}

_SENTINEL_RE = re.compile(r"^(?:9+|98|99|998|989|990|999|127)$")


def _golden_row(i: int) -> dict:
    # Ten women aged 55-64 and two aged 70-72, so the 65+ subgroup has a
    # known eligible count of two while the full cohort still has twelve.
    age = 55 + (i % 10) if i < 10 else 70 + (i - 10)
    return {
        "Sex": "2",
        "Age_at_diagnosis": age,
        "Tumor_Size_Summary_2016": 15 + 2 * (i % 15),
        "RX_Summ_Surg_Prim_Site_1998": SURGERY_CODES[i % 3],
        "Monthsfromdiagnosisto_treatment": 1 + (i % 5),
        "Behavior_code_ICD_O_3": "3",
        "EOD_10_extent_1988_2003": EOD_CODES[i % 4],
        "Year_of_diagnosis": 2000 + (i % 4),
    }


def _decoy_row(i: int) -> dict:
    row = _golden_row(i)
    kind = i % 8
    if kind == 0:
        row["Sex"] = "1"
    elif kind == 1:
        row["Age_at_diagnosis"] = 30
    elif kind == 2:
        row["Tumor_Size_Summary_2016"] = 5
    elif kind == 3:
        row["Tumor_Size_Summary_2016"] = 120
    elif kind == 4:
        row["RX_Summ_Surg_Prim_Site_1998"] = "030"
    elif kind == 5:
        row["Monthsfromdiagnosisto_treatment"] = 9
    elif kind == 6:
        row["Behavior_code_ICD_O_3"] = "2"
    else:
        row["EOD_10_extent_1988_2003"] = "99"
    return row


def _column_type(var_dtype: str) -> str:
    return "INTEGER" if var_dtype == "numeric" else "TEXT"


def _parse_codes(item: dict):
    values = []
    ranges = []

    def add_value(value):
        text = str(value)
        if text not in values:
            values.append(text)

    def add_range(lo, hi):
        try:
            pair = (int(lo), int(hi))
        except (TypeError, ValueError):
            return
        if pair not in ranges:
            ranges.append(pair)

    if not isinstance(item, dict):
        return values, ranges
    domain = item.get("domain")
    if isinstance(domain, dict):
        for value in domain.get("values") or []:
            if value is not None:
                add_value(value)
        for code_item in domain.get("codes") or []:
            if isinstance(code_item, dict):
                code = code_item.get("code")
                if code is not None and str(code).strip():
                    add_value(code)
            elif code_item is not None:
                add_value(code_item)
        for pair in domain.get("ranges") or []:
            if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                add_range(pair[0], pair[1])
    codes = item.get("codes")
    if isinstance(codes, str):
        for piece in codes.split("|"):
            token = piece.strip()
            if not token:
                continue
            code = token.split("=", 1)[0].strip()
            code = re.sub(r"\s*\(\+\d+ codes omitted\)\s*$", "", code).strip()
            if not code or "..." in code or "\u2026" in code:
                continue
            match = re.fullmatch(r"(-?\d+)\s*-\s*(-?\d+)", code)
            if match:
                add_range(match.group(1), match.group(2))
            else:
                add_value(code)
    return values, ranges


def _categorical_values(values: list, ranges: list) -> list:
    out = []
    for value in values:
        text = str(value)
        if text not in out:
            out.append(text)
    for lo, hi in ranges:
        if hi < lo:
            continue
        span = hi - lo
        if span <= 120:
            samples = range(lo, hi + 1)
        else:
            samples = [int(round(lo + span * step / 10)) for step in range(11)]
        for number in samples:
            text = str(number)
            if text not in out:
                out.append(text)
    if not out:
        out = ["A", "B", "C"]
    return out


def _sentinel_options(parsed_values: list, base: list, numeric: bool) -> list:
    options = [None]
    base_text = {str(value) for value in base}
    for value in parsed_values:
        text = str(value)
        if text not in base_text:
            converted = value
            if numeric:
                try:
                    converted = int(text)
                except (TypeError, ValueError):
                    converted = value
            if converted not in options:
                options.append(converted)
    candidates = list(parsed_values) + [str(value) for value in base]
    for text in candidates:
        text = str(text)
        if _SENTINEL_RE.match(text):
            converted = text
            if numeric:
                try:
                    converted = int(text)
                except (TypeError, ValueError):
                    converted = text
            if converted not in options:
                options.append(converted)
    return options


def _allowed_values(preferred, values, ranges):
    if not values and not ranges:
        return list(preferred)
    codes = set(values)
    return [v for v in preferred if str(v) in codes or (
        str(v).isdigit() and any(lo <= int(v) <= hi for lo, hi in ranges))]


def _is_numeric(item):
    dtype = str(item.get("dtype") or "").lower()
    domain = item.get("domain")
    kind = item.get("domain_type") or (domain.get("type") if isinstance(domain, dict) else "")
    return dtype == "numeric" or (not dtype and (
        str(kind).lower() == "numeric" or item["sql_name"].lower() in _DYNAMIC_NUMERIC_OVERRIDES))


def _plan_for_column(name: str, item: dict):
    values, ranges = _parse_codes(item or {})
    lowered = name.lower()
    numeric = _is_numeric(item)
    overrides = _DYNAMIC_NUMERIC_OVERRIDES if numeric else _DYNAMIC_CATEGORICAL_OVERRIDES
    preferred = overrides.get(lowered, [])
    if preferred and _allowed_values(preferred, values, ranges) == preferred:
        base = list(preferred)
    elif numeric:
        base = [int(v) for v in _categorical_values(values, ranges)
                if re.fullmatch(r"-?\d+", v)]
        base = list(dict.fromkeys(base)) or [0, 1, 2, 3, 4]
    elif item.get("dtype") == "date" and not (values or ranges):
        base = [f"{2000 + i % 23}-{1 + i % 12:02d}-{1 + i % 28:02d}" for i in range(TOTAL)]
    else:
        base = _categorical_values(values, ranges)
    sentinels = _sentinel_options(values, base, numeric)
    core = _clinical_values(lowered, numeric, base, values, ranges)
    if numeric:
        # Include endpoints and sample across wide ranges, even with overrides.
        base = list(dict.fromkeys(base + [n for pair in ranges for n in pair]))
    return core, base, sentinels, ranges if numeric else []


def _clinical_values(key, numeric, base, values, ranges):
    preferred = _CORE_VALUES.get(key)
    if key.startswith("vitalstatus"):
        preferred = ["1"]
    elif key.startswith("age") and numeric:
        preferred = range(45, 79)
    elif "tumorsize" in key.replace("_", "") and numeric:
        preferred = range(15, 61)
    if preferred:
        allowed = _allowed_values(preferred, values, ranges)
        if allowed:
            return allowed
    # Bundles have no frequencies. Use dictionary order as a stable proxy.
    known = [v for v in base if str(v).strip() and not _SENTINEL_RE.fullmatch(str(v))]
    return (known or base)[:4]


def _dynamic_rows(columns: list, items: dict, seed: int):
    rng = random.Random(seed)
    samples = []
    diverse_count = DYNAMIC_TOTAL - CLINICAL_CORE
    for name in columns:
        core, base, sentinels, ranges = _plan_for_column(name, items[name])
        column = rng.choices(core, k=CLINICAL_CORE)
        for lo, hi in ranges:
            if hi - lo > 120:
                base.extend(rng.choices(range(lo, hi + 1), k=32))
        column.extend(rng.choices(base, k=diverse_count))
        for i in rng.sample(range(CLINICAL_CORE, DYNAMIC_TOTAL), diverse_count // 25):
            column[i] = rng.choice(sentinels)
        samples.append(column)
    return zip(*samples)


def _resolve_mode(data_dict: dict) -> str:
    if data_dict.get("dynamic_cohort") is True:
        return "dynamic"
    if "expected_eligible" in data_dict and data_dict["expected_eligible"] is None:
        return "dynamic"
    return "golden"


def build(bundle: dict, data_dict: dict = None, seed: int = 7) -> dict:
    data_dict = data_dict or {}
    mode = _resolve_mode(data_dict)
    columns = []
    types = {}
    items = {}
    seen = set()
    for item in (bundle or {}).get("variables") or []:
        if not isinstance(item, dict):
            continue
        name = item.get("sql_name")
        if not isinstance(name, str) or not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        columns.append(name)
        types[name] = _column_type(item.get("dtype", "text"))
        if mode == "dynamic" and _is_numeric(item):
            types[name] = "INTEGER"
        items[name] = item
    for name in ("Year_of_diagnosis",):
        if name.lower() not in seen:
            columns.append(name)
            types[name] = "INTEGER"
            items[name] = {
                "sql_name": name,
                "dtype": "numeric",
                "domain_type": "numeric",
                "codes": "",
            }

    conn = sqlite3.connect(":memory:")
    definitions = ['"' + c.replace('"', '""') + '" ' + types[c] for c in columns]
    conn.execute("CREATE TABLE seer_base (" + ", ".join(definitions) + ")")
    placeholders = ", ".join("?" for _ in columns)
    insert = f"INSERT INTO seer_base VALUES ({placeholders})"
    if mode == "dynamic":
        conn.executemany(insert, _dynamic_rows(columns, items, seed))
    else:
        rows = []
        for i in range(GOLDEN):
            rows.append(_golden_row(i))
        for i in range(TOTAL - GOLDEN):
            rows.append(_decoy_row(i + GOLDEN))
        for row in rows:
            conn.execute(insert, [row.get(c) for c in columns])
    conn.commit()
    if mode == "dynamic":
        return {
            "conn": conn,
            "columns": columns,
            "rows": DYNAMIC_TOTAL,
            "expected": None,
            "mode": "dynamic",
        }
    expected = GOLDEN if data_dict.get("expected_eligible") is None else int(data_dict["expected_eligible"])
    return {
        "conn": conn,
        "columns": columns,
        "rows": len(rows),
        "expected": expected,
        "mode": "golden",
    }


def execute(prepared: dict, sql: str) -> dict:
    try:
        if not isinstance(prepared, dict) or prepared.get("conn") is None:
            return {"ok": False, "count": 0, "error": "missing dataset connection"}
        cursor = prepared["conn"].execute(sql)
        count = len(cursor.fetchall())
        return {"ok": True, "count": count, "error": ""}
    except (sqlite3.Error, UnicodeError, TypeError, OverflowError) as exc:
        return {"ok": False, "count": 0, "error": f"{type(exc).__name__}: {exc}"}
