"""V2: execution and cohort semantics (5 assertions).

EXEC.SUCCESS / COHORT.NONEMPTY / TIME.WINDOW / FOLLOWUP.COVERAGE / CRITERIA.CONSISTENT
"""
from __future__ import annotations

import re

from ..contracts import Verdict
from ..dataset import execute
from ..sqlparse import parse_sql
from ..sqlparse import nodes as N

TIME_VARS = {"monthsfromdiagnosisto_treatment", "survival_months"}
YEAR_VARS = {"year_of_diagnosis"}
MONTH_LIMIT = 24  # dictionary: months from diagnosis to treatment is blank above 24
YEAR_MIN, YEAR_MAX = 1975, 2030
DURATION_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(day|week|month|year)s?", re.IGNORECASE)
UNIT_DAYS = {"day": 1.0, "week": 7.0, "month": 30.44, "year": 365.25}


def _parse_timeframe(text: str):
    if not isinstance(text, str):
        return None
    match = DURATION_RE.search(text)
    if not match:
        return None
    return float(match.group(1)) * UNIT_DAYS[match.group(2).lower()]


def _time_predicates(query):
    out = []
    for cte in query.ctes:
        for pred in N.iter_predicates(cte.select.where):
            if isinstance(pred, N.Between) and isinstance(pred.operand, N.Col):
                if pred.operand.name.lower() in TIME_VARS | YEAR_VARS:
                    out.append((pred, pred.lo, pred.hi))
            elif isinstance(pred, N.Cmp) and isinstance(pred.left, N.Col) and isinstance(pred.right, N.Lit):
                if pred.left.name.lower() in TIME_VARS | YEAR_VARS:
                    out.append((pred, pred.right, pred.right))
            elif isinstance(pred, N.Cmp) and isinstance(pred.right, N.Col) and isinstance(pred.left, N.Lit):
                if pred.right.name.lower() in TIME_VARS | YEAR_VARS:
                    out.append((pred, pred.left, pred.left))
    return out


def _criteria_conflicts(query):
    constraints = {}
    for cte in query.ctes:
        for pred in N.iter_predicates(cte.select.where):
            if not isinstance(pred, N.Cmp) or not isinstance(pred.left, N.Col):
                continue
            col = pred.left.name.lower()
            if not isinstance(pred.right, N.Lit):
                continue
            constraints.setdefault(col, []).append((pred.op, pred.right.value))
    conflicts = []
    for col, items in constraints.items():
        eq = {str(v) for op, v in items if op in ("=", "==")}
        neq = {str(v) for op, v in items if op in ("!=", "<>")}
        overlap = eq & neq
        if overlap:
            conflicts.append(f"{col}: equality and inequality on {sorted(overlap)}")
    return conflicts


def run_v2(task: dict, prepared: dict, criteria: list, data_dict: dict = None) -> Verdict:
    verdict = Verdict("V2")
    data_dict = data_dict or {}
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

    result = execute(prepared, sql)
    if not result["ok"]:
        verdict.add("EXEC.SUCCESS", "fail", result["error"], code="V2.SQL_ERROR")
        verdict.add("COHORT.NONEMPTY", "skip", "execution failed")
    else:
        verdict.add("EXEC.SUCCESS", "pass", "query executed on seer_base")
        count, expected = result["count"], prepared.get("expected", 12)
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
        for pred, lo, hi in temporal:
            col = pred.operand.name.lower() if isinstance(pred, N.Between) else pred.left.name.lower()
            bounds = [lo.value, hi.value]
            if col in TIME_VARS:
                if any(isinstance(b, (int, float)) and (b < 0 or b > MONTH_LIMIT) for b in bounds):
                    problems.append(f"{col} window {bounds} outside 0-{MONTH_LIMIT} months")
            elif col in YEAR_VARS:
                if any(isinstance(b, (int, float)) and not (YEAR_MIN <= b <= YEAR_MAX) for b in bounds):
                    problems.append(f"{col} window {bounds} outside {YEAR_MIN}-{YEAR_MAX}")
        if problems:
            verdict.add("TIME.WINDOW", "fail", "; ".join(problems), code="TIME.WINDOW")
        else:
            verdict.add("TIME.WINDOW", "pass", f"{len(temporal)} temporal predicate(s) inside dictionary limits")

    protocol = task.get("protocol") or {}
    outcomes = list(protocol.get("primary_outcomes") or []) + list(protocol.get("secondary_outcomes") or [])
    followup_days = float(data_dict.get("followup_months", 24)) * UNIT_DAYS["month"]
    unknown, too_long = [], []
    for item in outcomes:
        days = _parse_timeframe((item or {}).get("timeFrame"))
        if days is None:
            unknown.append((item or {}).get("measure", "?"))
        elif days > followup_days:
            too_long.append(f"{item.get('measure')} {days:.0f}d > {followup_days:.0f}d")
    if too_long:
        verdict.add("FOLLOWUP.COVERAGE", "fail", "; ".join(too_long), code="FOLLOWUP.COVERAGE")
    elif unknown:
        verdict.add("FOLLOWUP.COVERAGE", "warn", "unparsable timeFrame: " + ", ".join(unknown),
                    code="FOLLOWUP.UNPARSED")
    else:
        verdict.add("FOLLOWUP.COVERAGE", "pass", f"all outcomes within {followup_days:.0f} days of follow-up")

    conflicts = _criteria_conflicts(query)
    if conflicts:
        verdict.add("CRITERIA.CONSISTENT", "fail", "; ".join(conflicts), code="CRITERIA.CONSISTENT")
    else:
        verdict.add("CRITERIA.CONSISTENT", "pass", "no contradictory predicates on the same column")
    return verdict
