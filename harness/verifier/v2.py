"""V2: execution and cohort semantics (5 assertions).

EXEC.SUCCESS / COHORT.NONEMPTY / TIME.WINDOW / FOLLOWUP.COVERAGE / CRITERIA.CONSISTENT
"""
from __future__ import annotations

import math
import re

from ..contracts import Verdict
from ..dataset import execute
from .v0 import _function_errors
from ..sqlparse import parse_sql
from ..sqlparse import nodes as N

TREATMENT_DELAY_VARS = {"monthsfromdiagnosisto_treatment"}
SURVIVAL_VARS = {"survival_months"}
TIME_VARS = TREATMENT_DELAY_VARS | SURVIVAL_VARS
YEAR_VARS = {"year_of_diagnosis"}
MONTH_LIMIT = 24  # dictionary: months from diagnosis to treatment is blank above 24
SURVIVAL_LIMIT = 9998
YEAR_MIN, YEAR_MAX = 1975, 2030
DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(day|week|month|year)s?", re.IGNORECASE)
UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.44, "year": 365.25}
FLIP_OP = {
    "<": ">", ">": "<", "<=": ">=", ">=": "<=",
    "=": "=", "==": "==", "!=": "!=", "<>": "<>",
}


def _parse_timeframe(text: str):
    if not isinstance(text, str):
        return None
    match = DURATION_RE.search(text)
    if not match:
        return None
    return float(match.group(1)) * UNIT_DAYS[match.group(2).lower()]


def _time_predicates(query):
    out = []
    wheres = []
    for cte in query.ctes:
        if cte.select is not None:
            wheres.append(cte.select.where)
    if query.final is not None:
        wheres.append(query.final.where)
    for where in wheres:
        for pred in N.iter_predicates(where):
            if isinstance(pred, N.Between) and isinstance(pred.operand, N.Col):
                if pred.operand.name.lower() in TIME_VARS | YEAR_VARS:
                    out.append((pred.operand.name.lower(), pred.lo, pred.hi, "BETWEEN"))
            elif isinstance(pred, N.Cmp) and isinstance(pred.left, N.Col) \
                    and isinstance(pred.right, N.Lit):
                if pred.left.name.lower() in TIME_VARS | YEAR_VARS:
                    out.append((pred.left.name.lower(), pred.right, pred.right, pred.op))
            elif isinstance(pred, N.Cmp) and isinstance(pred.right, N.Col) \
                    and isinstance(pred.left, N.Lit):
                if pred.right.name.lower() in TIME_VARS | YEAR_VARS:
                    out.append((pred.right.name.lower(), pred.left, pred.left, FLIP_OP.get(pred.op, pred.op)))
    return out


def _lit_value(node):
    if isinstance(node, N.Lit) and not isinstance(node.value, bool):
        return node.value
    return None


def _and_predicates(node, out):
    if node is None:
        return out
    if isinstance(node, N.BoolOp):
        if (node.op or "").upper() == "AND":
            for item in node.items:
                _and_predicates(item, out)
        return out
    if isinstance(node, (N.Cmp, N.InList, N.Between)):
        out.append(node)
    return out


def _lit_text(node):
    value = _lit_value(node)
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def _entry(constraints, col):
    return constraints.setdefault(col, {
        "eq": set(),
        "neq": set(),
        "in": [],
        "not_in": [],
        "lowers": [],
        "uppers": [],
    })


def _numeric_value(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value.bit_length() < 1024:
        return value
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _criteria_conflicts(query):
    constraints = {}
    wheres = []
    for cte in query.ctes:
        if cte.select is not None:
            wheres.append(cte.select.where)
    if query.final is not None:
        wheres.append(query.final.where)
    for where in wheres:
        for pred in _and_predicates(where, []):
            if isinstance(pred, N.Cmp):
                if isinstance(pred.left, N.Col) and isinstance(pred.right, N.Lit):
                    col = pred.left.name.lower()
                    op = pred.op
                    val = _lit_text(pred.right)
                elif isinstance(pred.right, N.Col) and isinstance(pred.left, N.Lit):
                    col = pred.right.name.lower()
                    op = FLIP_OP.get(pred.op, pred.op)
                    val = _lit_text(pred.left)
                else:
                    continue
                if val is None:
                    continue
                entry = _entry(constraints, col)
                if op in ("=", "=="):
                    entry["eq"].add(str(val))
                elif op in ("!=", "<>"):
                    entry["neq"].add(str(val))
                elif op in (">", ">=", "<", "<="):
                    num = _numeric_value(val)
                    if num is not None:
                        if op in (">", ">="):
                            entry["lowers"].append((num, op == ">"))
                        else:
                            entry["uppers"].append((num, op == "<"))
            elif isinstance(pred, N.InList) and isinstance(pred.operand, N.Col):
                vals = set()
                for item in pred.items:
                    text = _lit_text(item)
                    if text is not None:
                        vals.add(text)
                if vals and (pred.neg or all(_lit_text(i) is not None for i in pred.items)):
                    entry = _entry(constraints, pred.operand.name.lower())
                    entry["not_in" if pred.neg else "in"].append(vals)
            elif isinstance(pred, N.Between) and isinstance(pred.operand, N.Col):
                if not pred.neg and isinstance(pred.lo, N.Lit) and isinstance(pred.hi, N.Lit):
                    lo = _numeric_value(pred.lo.value)
                    hi = _numeric_value(pred.hi.value)
                    if lo is not None and hi is not None:
                        entry = _entry(constraints, pred.operand.name.lower())
                        entry["lowers"].append((lo, False))
                        entry["uppers"].append((hi, False))

    conflicts = []
    for col, entry in constraints.items():
        eq = entry["eq"]
        neq = entry["neq"]
        overlap = eq & neq
        if overlap:
            conflicts.append(f"{col}: equality and inequality on {sorted(overlap)}")
        if len(eq) > 1:
            conflicts.append(f"{col}: conflicting equality values {sorted(eq)}")
        allowed = list(entry["in"]) + ([eq] if eq else [])
        excluded = neq.union(*entry["not_in"])
        candidates = set.intersection(*allowed) - excluded if allowed else None

        lowers = entry["lowers"]
        uppers = entry["uppers"]
        tight_lo = None
        lo_strict = False
        if lowers:
            tight_lo = max(value for value, _strict in lowers)
            lo_strict = any(strict for value, strict in lowers if value == tight_lo)
        tight_hi = None
        hi_strict = False
        if uppers:
            tight_hi = min(value for value, _strict in uppers)
            hi_strict = any(strict for value, strict in uppers if value == tight_hi)
        if tight_lo is not None and tight_hi is not None:
            if tight_lo > tight_hi or (
                    tight_lo == tight_hi and (lo_strict or hi_strict)):
                conflicts.append(
                    f"{col}: numeric bounds conflict ({tight_lo} > {tight_hi})")
            elif tight_lo == tight_hi and str(tight_lo) in excluded:
                conflicts.append(f"{col}: only feasible bound is excluded")
        if candidates is not None:
            for val in candidates:
                num = _numeric_value(val)
                if num is None:
                    break
                if tight_lo is not None and (num < tight_lo or (num == tight_lo and lo_strict)):
                    continue
                if tight_hi is not None and (num > tight_hi or (num == tight_hi and hi_strict)):
                    continue
                break
            else:
                conflicts.append(f"{col}: no equality or IN value satisfies all constraints")
    return conflicts


def run_v2(task: dict, prepared: dict, criteria: list, data_dict: dict = None) -> Verdict:
    verdict = Verdict("V2")
    data_dict = data_dict if isinstance(data_dict, dict) else {}
    task = task if isinstance(task, dict) else {}
    prepared = prepared if isinstance(prepared, dict) else {}
    sql = task.get("t4_sql") or ""
    if not sql:
        for name in ("EXEC.SUCCESS", "COHORT.NONEMPTY", "TIME.WINDOW",
                     "FOLLOWUP.COVERAGE", "CRITERIA.CONSISTENT"):
            verdict.add(name, "skip", "no T4 SQL in this task")
        return verdict
    query, errors, _ = parse_sql(sql)
    if errors:
        for name in ("EXEC.SUCCESS", "COHORT.NONEMPTY", "TIME.WINDOW",
                     "FOLLOWUP.COVERAGE", "CRITERIA.CONSISTENT"):
            verdict.add(name, "skip", "SQL did not parse; execution skipped")
        return verdict

    blocked = _function_errors(query)
    result = ({"ok": False, "error": blocked[0]["message"]} if blocked
              else execute(prepared, sql))
    if not result["ok"]:
        verdict.add("EXEC.SUCCESS", "fail", result["error"], code="V2.SQL_ERROR")
        verdict.add("COHORT.NONEMPTY", "skip", "execution failed")
    else:
        verdict.add("EXEC.SUCCESS", "pass", "query executed on seer_base")
        count = result["count"]
        if prepared.get("mode") == "dynamic":
            total = _numeric_value(prepared.get("rows")) or 200
            if count == 0:
                verdict.add("COHORT.NONEMPTY", "fail",
                            "only 0 rows survived the dynamic cohort filter",
                            code="COHORT.NONEMPTY", count=count, rows=total)
            elif count >= total:
                verdict.add("COHORT.NONEMPTY", "fail",
                            f"{count} rows: criteria did not narrow the {total}-row cohort",
                            code="COHORT.OVERINCLUSIVE", count=count, rows=total)
            else:
                verdict.add("COHORT.NONEMPTY", "pass",
                            f"{count} of {total} rows selected from dynamic cohort",
                            count=count, rows=total)
        else:
            expected = _numeric_value(prepared.get("expected"))
            if expected is None:
                expected = 12
            if count == expected:
                verdict.add("COHORT.NONEMPTY", "pass", f"{count} rows (expected {expected})")
            elif count > expected:
                verdict.add("COHORT.NONEMPTY", "fail",
                            f"{count} rows: criteria too loose, expected {expected}",
                            code="COHORT.OVERINCLUSIVE", count=count, expected=expected)
            elif count >= max(1, expected - 2):
                verdict.add("COHORT.NONEMPTY", "warn", f"{count} rows, expected {expected}",
                            code="COHORT.DRIFT", count=count, expected=expected)
            else:
                verdict.add("COHORT.NONEMPTY", "fail",
                            f"only {count} rows survived, expected {expected}",
                            code="COHORT.NONEMPTY", count=count, expected=expected)

    temporal = _time_predicates(query)
    if not temporal:
        verdict.add("TIME.WINDOW", "skip", "no diagnosis-to-treatment time window in SQL")
    else:
        problems = []
        for col, lo, hi, op in temporal:
            bounds = [_numeric_value(_lit_value(b)) for b in (lo, hi)]
            if None in bounds:
                problems.append(f"{col} requires numeric time bounds")
                continue
            if col in YEAR_VARS:
                lower, upper = YEAR_MIN, YEAR_MAX
            else:
                lower = 0
                upper = SURVIVAL_LIMIT if col in SURVIVAL_VARS else MONTH_LIMIT
            if (any(not lower <= b <= upper for b in bounds)
                    or (op == ">" and bounds[0] == upper)
                    or (op == "<" and bounds[0] == lower)):
                problems.append(f"{col} {op} {bounds} outside {lower}-{upper}")
        if problems:
            verdict.add("TIME.WINDOW", "fail", "; ".join(problems), code="TIME.WINDOW")
        else:
            verdict.add("TIME.WINDOW", "pass",
                        f"{len(temporal)} temporal predicate(s) inside dictionary limits")

    protocol = task.get("protocol") or {}
    if not isinstance(protocol, dict):
        protocol = {}
    primary_outcomes = protocol.get("primary_outcomes")
    secondary_outcomes = protocol.get("secondary_outcomes")
    outcomes = (list(primary_outcomes) if isinstance(primary_outcomes, list) else []) + \
        (list(secondary_outcomes) if isinstance(secondary_outcomes, list) else [])
    months = _numeric_value(data_dict.get("followup_months", 24))
    followup_days = months * UNIT_DAYS["month"] if months is not None else None
    unknown, too_long = [], []
    for item in outcomes:
        if not isinstance(item, dict):
            unknown.append(str(item))
            continue
        days = _parse_timeframe(item.get("timeFrame"))
        if days is None:
            label = item.get("measure")
            unknown.append(label if isinstance(label, str) and label else "?")
        elif followup_days is not None and days > followup_days:
            too_long.append(f"{item.get('measure')} {days:.0f}d > {followup_days:.0f}d")
    if too_long:
        verdict.add("FOLLOWUP.COVERAGE", "fail", "; ".join(too_long), code="FOLLOWUP.COVERAGE")
    elif not outcomes:
        verdict.add("FOLLOWUP.COVERAGE", "skip", "no protocol outcomes available")
    elif followup_days is None:
        verdict.add("FOLLOWUP.COVERAGE", "warn", "unknown follow-up duration",
                    code="FOLLOWUP.UNPARSED")
    elif unknown:
        verdict.add("FOLLOWUP.COVERAGE", "warn", "unparsable timeFrame: " + ", ".join(unknown),
                    code="FOLLOWUP.UNPARSED")
    else:
        verdict.add("FOLLOWUP.COVERAGE", "pass",
                    f"all outcomes within {followup_days:.0f} days of follow-up")

    conflicts = _criteria_conflicts(query)
    if conflicts:
        verdict.add("CRITERIA.CONSISTENT", "fail", "; ".join(conflicts),
                    code="CRITERIA.CONSISTENT")
    else:
        verdict.add("CRITERIA.CONSISTENT", "pass",
                    "no contradictory predicates on the same column")
    return verdict
