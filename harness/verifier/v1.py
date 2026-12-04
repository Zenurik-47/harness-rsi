"""V1: dictionary and code-level checks (5 assertions).

VAR.IN_T3 / CODE.DOMAIN / CODE.VERSION_GUARD / CODE.SYNTAX / COVERAGE.CRITERIA

Every check works on the parsed AST plus the ingested dictionary. A column that
is missing from the T3 bundle fails VAR.IN_T3 and is not domain-checked, so one
mistake does not produce a cascade of invented findings.
"""
from __future__ import annotations

import re

from ..contracts import Verdict
from ..sqlparse import parse_sql
from ..sqlparse import nodes as N

ERA_RE = re.compile(r"(19\d{2}|20\d{2})")


def _var_for(name: str, lookup: dict):
    return lookup.get((name or "").lower())


def _numeric(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _in_ranges(value, ranges) -> bool:
    num = _numeric(value)
    if num is None:
        return False
    return any(lo <= num <= hi for lo, hi in ranges)


def _domain_state(var, lit):
    """Return True/False when the domain can decide, None when unverified."""
    domain = var.domain or {}
    kind = domain.get("type", "unknown")
    if kind == "unknown":
        return None
    values = [str(v) for v in domain.get("values", [])]
    ranges = domain.get("ranges", [])
    raw = lit.value
    if lit.kind == "num":
        text = str(int(raw)) if isinstance(raw, float) and raw.is_integer() else str(raw)
    else:
        text = str(raw)
    if any(text == v for v in values):
        return True
    if ranges and _in_ranges(text, ranges):
        return True
    if kind == "numeric" and not values:
        return _in_ranges(text, ranges)
    if kind == "mixed":
        return _in_ranges(text, ranges) if ranges else False
    return False


def _zero_padded_codes(var) -> bool:
    """True when the dictionary stores at least one code with a leading zero.

    Numeric variables are exempt: '040' there means the number 40, not a code.
    """
    values = [v for v in (var.domain or {}).get("values", []) if str(v).isdigit()]
    if not values or var.dtype == "numeric":
        return False
    return any(len(v) >= 2 and v.startswith("0") for v in values)


def _predicate_literals(pred):
    """Yield (column_name, literal) pairs for leaf predicates."""
    if isinstance(pred, N.Cmp):
        if isinstance(pred.left, N.Col) and isinstance(pred.right, N.Lit):
            yield pred.left.name, pred.right
        elif isinstance(pred.right, N.Col) and isinstance(pred.left, N.Lit):
            yield pred.right.name, pred.left
    elif isinstance(pred, N.InList):
        if isinstance(pred.operand, N.Col):
            for item in pred.items:
                if isinstance(item, N.Lit):
                    yield pred.operand.name, item
    elif isinstance(pred, N.Between):
        if isinstance(pred.operand, N.Col):
            for item in (pred.lo, pred.hi):
                if isinstance(item, N.Lit):
                    yield pred.operand.name, item
    elif isinstance(pred, N.IsNull):
        if isinstance(pred.operand, N.Col):
            yield pred.operand.name, None


def run_v1(task: dict, bundle: dict, criteria: list, dictionary) -> Verdict:
    verdict = Verdict("V1")
    sql = task.get("t4_sql") or ""
    if not sql:
        verdict.add("VAR.IN_T3", "skip", "no T4 SQL in this task")
        return verdict
    query, errors, _ = parse_sql(sql)
    if errors:
        for name in ("VAR.IN_T3", "CODE.DOMAIN", "CODE.VERSION_GUARD",
                     "CODE.SYNTAX", "COVERAGE.CRITERIA"):
            verdict.add(name, "skip", "SQL did not parse; V1 not applicable")
        return verdict

    cte_names = {c.name.lower() for c in query.ctes}
    bundle_names = {(v.get("sql_name") or "").lower() for v in bundle.get("variables", [])}
    lookup = {}
    for var in (dictionary.variables if dictionary else []):
        lookup[var.sql_name.lower()] = var
        lookup.setdefault(var.name.lower(), var)

    columns = []
    for cte in query.ctes:
        for col in N.iter_columns(cte.select.where):
            key = col.name.lower()
            if key in cte_names or key == "seer_base":
                continue
            if key not in columns:
                columns.append(key)

    unknown = [c for c in columns if c not in bundle_names]
    if not bundle_names:
        verdict.add("VAR.IN_T3", "skip", "no T3 bundle attached")
    elif unknown:
        verdict.add("VAR.IN_T3", "fail",
                    "columns absent from the T3 bundle: " + ", ".join(sorted(unknown)),
                    code="VAR.IN_T3", columns=sorted(unknown))
    else:
        verdict.add("VAR.IN_T3", "pass", f"all {len(columns)} columns come from the T3 bundle")

    violations = {"CODE.DOMAIN": [], "CODE.VERSION_GUARD": [], "CODE.SYNTAX": []}
    unverified = set()
    for cte in query.ctes:
        for pred in N.iter_predicates(cte.select.where):
            for col_name, lit in _predicate_literals(pred) or []:
                var = _var_for(col_name, lookup)
                if var is None or lit is None:
                    continue
                where = {"column": var.sql_name, "value": lit.value, "line": lit.line}
                if lit.kind == "str" and lit.value != lit.value.strip():
                    violations["CODE.SYNTAX"].append({**where, "message": "literal has leading/trailing whitespace"})
                if lit.kind == "str" and not str(lit.value).strip():
                    violations["CODE.SYNTAX"].append({**where, "message": "empty string literal"})
                if _zero_padded_codes(var) and lit.kind == "num":
                    violations["CODE.VERSION_GUARD"].append({
                        **where,
                        "message": f"unquoted number on zero-padded code column; use '{int(lit.value):03d}'",
                    })
                era = ERA_RE.search(var.name)
                if era and lit.kind == "str" and lit.value and lit.value[0].isalpha() \
                        and var.domain_type in ("numeric", "mixed") and var.code_ranges:
                    violations["CODE.VERSION_GUARD"].append({
                        **where,
                        "message": f"value shape does not match the {era.group(1)} code list",
                    })
                if var.dtype == "numeric" and lit.kind == "str" and _numeric(lit.value) is None:
                    violations["CODE.SYNTAX"].append({**where, "message": "non-numeric value on a numeric variable"})
                    continue
                state = _domain_state(var, lit)
                if state is None:
                    unverified.add(var.sql_name)
                elif state is False:
                    hint = _hint(var)
                    violations["CODE.DOMAIN"].append({**where, "message": f"value not in dictionary domain{hint}"})

    for name, items in violations.items():
        if items:
            verdict.add(name, "fail", items[0]["message"], code=name, violations=items[:8])
        else:
            verdict.add(name, "pass", "no violations")
    if unverified:
        verdict.add("CODE.DOMAIN", "warn",
                    "domain unverified for: " + ", ".join(sorted(unverified)),
                    code="DICT.UNVERIFIED_DOMAIN")

    tags = [c.tag for c in query.ctes if c.tag]
    expected = [c["id"] for c in criteria]
    missing = [c for c in expected if c not in tags]
    extra = [t for t in tags if t not in expected]
    if missing or extra:
        verdict.add("COVERAGE.CRITERIA", "fail",
                    f"missing tags {missing}; unexpected tags {extra}",
                    code="COVERAGE.CRITERIA", missing=missing, extra=extra)
    else:
        verdict.add("COVERAGE.CRITERIA", "pass", f"{len(expected)} criteria covered by tags")
    return verdict


def _hint(var) -> str:
    domain = var.domain or {}
    values = [str(v) for v in domain.get("values", [])][:6]
    ranges = domain.get("ranges", [])
    bits = []
    if values:
        bits.append("values " + "/".join(values))
    if ranges:
        bits.append("ranges " + ", ".join(f"{lo}-{hi}" for lo, hi in ranges))
    return " (" + "; ".join(bits) + ")" if bits else ""
