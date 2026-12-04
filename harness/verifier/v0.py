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
    empties = [k for k in TEXT_FIELDS if k in protocol and isinstance(protocol[k], str) and not protocol[k].strip()]
    if isinstance(protocol.get("treatments"), list) and not protocol["treatments"]:
        empties.append("treatments")
    if isinstance(protocol.get("primary_outcomes"), list) and not protocol["primary_outcomes"]:
        empties.append("primary_outcomes")
    eligibility = protocol.get("eligibility", "")
    if isinstance(eligibility, str) and eligibility:
        if "Inclusion" not in eligibility or "Exclusion" not in eligibility:
            empties.append("eligibility(sections)")
    if empties:
        verdict.add("FIELD.NO_EMPTY", "fail", f"empty or incomplete: {', '.join(empties)}",
                    code="FIELD.NO_EMPTY", fields=empties)
    else:
        verdict.add("FIELD.NO_EMPTY", "pass", "no empty required fields")


def _order_t3_before_t4(verdict: Verdict, trace: list) -> None:
    seq = {}
    for event in trace:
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
    parse_failures = 0
    for err in errors:
        if err["code"] == "PARSE.PROSE":
            verdict.add("DIALECT.NO_PROSE", "fail", err["message"], code=err["code"],
                        line=err["line"], col=err["col"])
        else:
            parse_failures += 1
            verdict.add("PARSE.SQL", "fail", err["message"], code=err["code"],
                        line=err["line"], col=err["col"])
    if "DIALECT.NO_PROSE" not in {f.assertion for f in verdict.findings}:
        verdict.add("DIALECT.NO_PROSE", "pass", "no free-text conditions or unattached comments")

    ctes = query.ctes or []
    if not ctes:
        verdict.add("PARSE.SQL", "fail", "no CTE found", code="PARSE.NO_SEER_BASE")
    else:
        if (ctes[0].select.source or "").lower() != "seer_base":
            verdict.add("PARSE.SQL", "fail", "first CTE must read FROM seer_base",
                        code="PARSE.NO_SEER_BASE", cte=ctes[0].name)
        if len(ctes) > MAX_CTE:
            verdict.add("PARSE.SQL", "fail", f"{len(ctes)} CTEs exceeds limit {MAX_CTE}",
                        code="PARSE.CTE_LIMIT")
        untagged = [c.name for c in ctes if not c.tag]
        if untagged:
            verdict.add("PARSE.SQL", "fail", f"CTE without @criterion tag: {', '.join(untagged)}",
                        code="PARSE.NO_CRITERION_TAG")
    for cte in ctes:
        for node in _walk_functions(cte.select.where):
            if node.name.lower() not in ALLOWED_FUNCS:
                verdict.add("PARSE.SQL", "fail", f"function {node.name}() is not allowed",
                            code="PARSE.FUNC_NOT_ALLOWED", cte=cte.name)
    if not any(f.assertion == "PARSE.SQL" and f.status == "fail" for f in verdict.findings):
        verdict.add("PARSE.SQL", "pass", "SQL parsed by the subset grammar")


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
    return out


def run_v0(task: dict, trace: list = None, sql: str = None) -> Verdict:
    """task keys: protocol, covariates, t4_sql."""
    verdict = Verdict("V0")
    protocol = task.get("protocol")
    if protocol is not None:
        _schema_protocol(verdict, protocol)
        _field_no_empty(verdict, protocol)
    covariates = task.get("covariates")
    if covariates is not None:
        _schema_covariates(verdict, covariates)
    sql = sql if sql is not None else task.get("t4_sql")
    if sql:
        _sql_checks(verdict, sql)
    _order_t3_before_t4(verdict, trace or [])
    return verdict
