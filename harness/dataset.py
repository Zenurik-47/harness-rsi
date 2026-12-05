"""Synthetic seer_base for V2 execution (200 rows, 12 known eligible).

Not patient data. The generator plants exactly twelve rows that satisfy the
demo criteria and makes every other row violate exactly one criterion, so
COHORT.NONEMPTY can be checked against a known answer.
"""
from __future__ import annotations

import sqlite3

GOLDEN = 12
TOTAL = 200

SURGERY_CODES = ["020", "021", "022"]
EOD_CODES = ["10", "20", "30", "40"]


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


def build(bundle: dict, data_dict: dict = None, seed: int = 7) -> dict:
    data_dict = data_dict or {}
    columns = []
    types = {}
    for item in bundle.get("variables", []):
        name = item.get("sql_name")
        if not name or name in types:
            continue
        columns.append(name)
        types[name] = _column_type(item.get("dtype", "text"))
    for name in ("Year_of_diagnosis",):
        if name not in types:
            columns.append(name)
            types[name] = "INTEGER"

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE seer_base (" + ", ".join(f'"{c}" {types[c]}' for c in columns) + ")")
    rows = []
    for i in range(GOLDEN):
        rows.append(_golden_row(i))
    for i in range(TOTAL - GOLDEN):
        rows.append(_decoy_row(i + GOLDEN))
    placeholders = ", ".join("?" for _ in columns)
    for row in rows:
        conn.execute(f"INSERT INTO seer_base VALUES ({placeholders})",
                     [row.get(c) for c in columns])
    conn.commit()
    return {
        "conn": conn,
        "columns": columns,
        "rows": len(rows),
        "expected": GOLDEN if data_dict.get("expected_eligible") is None else int(data_dict["expected_eligible"]),
    }


def execute(prepared: dict, sql: str) -> dict:
    try:
        cursor = prepared["conn"].execute(sql)
        count = len(cursor.fetchall())
        return {"ok": True, "count": count, "error": ""}
    except sqlite3.Error as exc:
        return {"ok": False, "count": 0, "error": f"{type(exc).__name__}: {exc}"}
