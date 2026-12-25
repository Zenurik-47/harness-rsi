"""V0: structure and format (6 assertions).

SCHEMA.PROTOCOL / SCHEMA.COVARIATES / PARSE.SQL / DIALECT.NO_PROSE /
ORDER.T3_BEFORE_T4 / FIELD.NO_EMPTY
"""
from __future__ import annotations

from ..contracts import Verdict
from ..sqlparse import nodes as N
from ..sqlparse import parse_sql

PROTOCOL_FIELDS = {
    "question": str,
    "enrollment_count": int,
    "treatments": list,
    "eligibility": str,
    "allocation": str,
    "intervention_model": str,
    "masking": str,
    "primary_outcomes": list,
    "secondary_outcomes": list,
    "handling_interim_events": str,
}
TEXT_FIELDS = [
    "question", "eligibility", "allocation", "intervention_model", "masking",
    "handling_interim_events",
]
ALLOWED_FUNCS = {"julianday", "date"}
MAX_CTE = 12


def _schema_protocol(verdict: Verdict, protocol: dict) -> None:
    if not isinstance(protocol, dict) or not protocol:
        verdict.add("SCHEMA.PROTOCOL", "fail", "protocol output missing or not an object",
                    code="SCHEMA.PROTOCOL", field="*")
        return
    missing = [k for k in PROTOCOL_FIELDS if k not in protocol]
    if missing:
        verdict.add("SCHEMA.PROTOCOL", "fail", f"missing fields: {', '.join(missing)}",
                    code="SCHEMA.PROTOCOL", fields=missing)
        return
    bad = []
    for key, expected in PROTOCOL_FIELDS.items():
        if not isinstance(protocol[key], expected):
            bad.append(f"{key}: expected {expected.__name__}")
    if not bad:
        treatments = protocol.get("treatments")
        if not isinstance(treatments, list) or len(treatments) < 2:
            bad.append("treatments: expected at least 2 treatment entries")
        else:
            for index, item in enumerate(treatments):
                if not isinstance(item, dict):
                    bad.append(f"treatments[{index}]: expected object")
                    continue
                for key in ("group", "treatment"):
                    value = item.get(key)
                    if not isinstance(value, str) or not value.strip():
                        bad.append(f"treatments[{index}].{key}: expected non-empty string")
        primary = protocol.get("primary_outcomes")
        if not isinstance(primary, list) or len(primary) < 1:
            bad.append("primary_outcomes: expected at least 1 outcome")
        else:
            for index, item in enumerate(primary):
                if not isinstance(item, dict):
                    bad.append(f"primary_outcomes[{index}]: expected object")
                    continue
                for key in ("measure", "timeFrame"):
                    value = item.get(key)
                    if not isinstance(value, str) or not value.strip():
                        bad.append(f"primary_outcomes[{index}].{key}: expected non-empty string")
        secondary = protocol.get("secondary_outcomes")
        if isinstance(secondary, list):
            for index, item in enumerate(secondary):
                if not isinstance(item, dict):
                    bad.append(f"secondary_outcomes[{index}]: expected object")
    if bad:
        verdict.add("SCHEMA.PROTOCOL", "fail", "; ".join(bad), code="SCHEMA.PROTOCOL")
        return
    verdict.add("SCHEMA.PROTOCOL", "pass", "all ten protocol fields present")


def _schema_covariates(verdict: Verdict, covariates) -> None:
    if not isinstance(covariates, list) or not covariates:
        verdict.add("SCHEMA.COVARIATES", "fail", "covariates must be a non-empty list",
                    code="SCHEMA.COVARIATES")
        return
    bad = [c for c in covariates if not isinstance(c, str) or not c.strip()]
    if bad:
        verdict.add("SCHEMA.COVARIATES", "fail", f"{len(bad)} empty/non-string entries",
                    code="SCHEMA.COVARIATES")
        return
    verdict.add("SCHEMA.COVARIATES", "pass", f"{len(covariates)} covariate names")


def _field_no_empty(verdict: Verdict, protocol: dict) -> None:
    if not isinstance(protocol, dict) or not protocol:
        verdict.add("FIELD.NO_EMPTY", "fail", "protocol output missing or not an object",
                    code="FIELD.NO_EMPTY", field="*")
        return
    empties = [k for k in TEXT_FIELDS if k in protocol and isinstance(protocol[k], str) and not protocol[k].strip()]
    if isinstance(protocol.get("treatments"), list) and not protocol["treatments"]:
        empties.append("treatments")
    if isinstance(protocol.get("primary_outcomes"), list) and not protocol["primary_outcomes"]:
        empties.append("primary_outcomes")
    eligibility = protocol.get("eligibility", "")
    if isinstance(eligibility, str) and eligibility:
        lowered = eligibility.lower()
        if "inclusion" not in lowered or "exclusion" not in lowered:
            empties.append("eligibility(sections)")
    if empties:
        verdict.add("FIELD.NO_EMPTY", "fail", f"empty or incomplete: {', '.join(empties)}",
                    code="FIELD.NO_EMPTY", fields=empties)
    else:
        verdict.add("FIELD.NO_EMPTY", "pass", "no empty required fields")


def _order_t3_before_t4(verdict: Verdict, trace: list) -> None:
    seq = {}
    for event in trace:
        if not isinstance(event, dict) or not isinstance(event.get("seq"), int):
            continue
        if event.get("kind") == "tool" and event.get("tool") in ("T3", "T4"):
            seq.setdefault(event["tool"], event["seq"])
    if "T3" not in seq or "T4" not in seq:
        verdict.add("ORDER.T3_BEFORE_T4", "skip", "T3 or T4 not executed yet")
        return
    if seq["T3"] < seq["T4"]:
        verdict.add("ORDER.T3_BEFORE_T4", "pass", "T3 executed before T4")
    else:
        verdict.add("ORDER.T3_BEFORE_T4", "fail", "T4 ran before T3", code="ORDER.T3_BEFORE_T4")


def _sql_checks(verdict: Verdict, sql: str) -> None:
    query, errors, _warnings = parse_sql(sql)
    prose_errs = []
    sql_errs = []
    for err in errors:
        if err.get("code") == "PARSE.PROSE":
            prose_errs.append(err)
        else:
            sql_errs.append(err)
    if prose_errs:
        first = prose_errs[0]
        verdict.add("DIALECT.NO_PROSE", "fail", first.get("message", ""),
                    code="PARSE.PROSE", sub_errors=prose_errs,
                    line=first.get("line", 0), col=first.get("col", 0))
    else:
        verdict.add("DIALECT.NO_PROSE", "pass", "no free-text conditions or unattached comments")

    ctes = query.ctes or []
    if not ctes:
        sql_errs.append({"code": "PARSE.NO_SEER_BASE", "message": "no CTE found"})
    else:
        names = [c.name.lower() for c in ctes]
        if len(set(names)) != len(names) or "seer_base" in names or "" in names:
            sql_errs.append({"code": "PARSE.CTE_CHAIN",
                             "message": "CTE names must be unique and cannot shadow seer_base"})
        if (ctes[0].select.source or "").lower() != "seer_base":
            sql_errs.append({
                "code": "PARSE.NO_SEER_BASE",
                "message": "first CTE must read FROM seer_base",
                "cte": ctes[0].name,
            })
        for index in range(1, len(ctes)):
            prev_name = ctes[index - 1].name
            current = ctes[index]
            source = current.select.source if current.select is not None else None
            if (source or "").lower() != prev_name.lower():
                sql_errs.append({
                    "code": "PARSE.CTE_CHAIN",
                    "message": (
                        f"CTE {current.name} must read FROM previous CTE "
                        f"{prev_name}, got {source}"
                    ),
                    "cte": current.name,
                })
        last = ctes[-1]
        final = query.final
        if final is None or (final.source or "").lower() != last.name.lower():
            got = None if final is None else final.source
            sql_errs.append({
                "code": "PARSE.FINAL_SOURCE",
                "message": f"final SELECT must read FROM last CTE {last.name}, got {got}",
            })
        if final is not None and final.where is not None:
            sql_errs.append({
                "code": "PARSE.FINAL_WHERE",
                "message": "final SELECT must not add a WHERE clause",
            })
        if len(ctes) > MAX_CTE:
            sql_errs.append({
                "code": "PARSE.CTE_LIMIT",
                "message": f"{len(ctes)} CTEs exceeds limit {MAX_CTE}",
            })
        untagged = [c.name for c in ctes if not c.tag]
        if untagged:
            sql_errs.append({
                "code": "PARSE.NO_CRITERION_TAG",
                "message": f"CTE without @criterion tag: {', '.join(untagged)}",
                "ctes": untagged,
            })
    sql_errs.extend(_function_errors(query))
    if sql_errs:
        first = sql_errs[0]
        verdict.add("PARSE.SQL", "fail", first.get("message", ""),
                    code=first.get("code", ""), sub_errors=sql_errs,
                    line=first.get("line", 0), col=first.get("col", 0))
    else:
        verdict.add("PARSE.SQL", "pass", "SQL parsed by the subset grammar")


def _function_errors(query):
    errors = []
    scopes = [(cte.select, {"cte": cte.name}) for cte in query.ctes]
    scopes.append((query.final, {"scope": "final"}))
    for select, location in scopes:
        if select is None:
            continue
        for node in _walk_functions([select.cols, select.where]):
            if node.name.lower() not in ALLOWED_FUNCS:
                errors.append({"code": "PARSE.FUNC_NOT_ALLOWED",
                               "message": f"function {node.name}() is not allowed",
                               **location})
    return errors


def _walk_functions(node, out=None):
    if out is None:
        out = []
    if node is None:
        return out
    if isinstance(node, N.Func):
        out.append(node)
        for arg in node.args:
            _walk_functions(arg, out)
    elif isinstance(node, (N.Cmp, N.Bin)):
        _walk_functions(node.left, out)
        _walk_functions(node.right, out)
    elif isinstance(node, N.InList):
        _walk_functions(node.operand, out)
        for item in node.items:
            _walk_functions(item, out)
    elif isinstance(node, N.Between):
        _walk_functions(node.operand, out)
        _walk_functions(node.lo, out)
        _walk_functions(node.hi, out)
    elif isinstance(node, N.IsNull):
        _walk_functions(node.operand, out)
    elif isinstance(node, N.BoolOp):
        for item in node.items:
            _walk_functions(item, out)
    elif isinstance(node, (N.NotOp, N.Neg)):
        _walk_functions(node.operand, out)
    elif isinstance(node, list):
        for item in node:
            _walk_functions(item, out)
    return out


def run_v0(task: dict, trace: list = None, sql: str = None) -> Verdict:
    """task keys: protocol, covariates, t4_sql."""
    verdict = Verdict("V0")
    task = task if isinstance(task, dict) else {}
    protocol = task.get("protocol")
    if protocol is None:
        verdict.add("SCHEMA.PROTOCOL", "skip", "protocol not provided")
        verdict.add("FIELD.NO_EMPTY", "skip", "protocol not provided")
    else:
        _schema_protocol(verdict, protocol)
        _field_no_empty(verdict, protocol)
    covariates = task.get("covariates")
    if covariates is None:
        verdict.add("SCHEMA.COVARIATES", "skip", "covariates not provided")
    else:
        _schema_covariates(verdict, covariates)
    sql = sql if sql is not None else task.get("t4_sql")
    if sql is None:
        verdict.add("DIALECT.NO_PROSE", "skip", "no T4 SQL in this task")
        verdict.add("PARSE.SQL", "skip", "no T4 SQL in this task")
    elif not isinstance(sql, str) or not sql.strip():
        verdict.add("DIALECT.NO_PROSE", "skip", "empty SQL")
        verdict.add("PARSE.SQL", "fail", "SQL is empty", code="PARSE.SYNTAX")
    else:
        _sql_checks(verdict, sql)
    _order_t3_before_t4(verdict, trace or [])
    return verdict
