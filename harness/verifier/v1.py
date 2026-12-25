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
    values = [str(v) for v in (domain.get("values") or [])]
    ranges = domain.get("ranges") or []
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
    values = [str(v) for v in ((var.domain or {}).get("values") or []) if str(v).isdigit()]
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


def _first_message(first: dict) -> str:
    return f"{first['column']}={first['value']!r}: {first['message']}"


def _expression_key(node):
    """Compare expressions independently of source locations and identifier case."""
    if isinstance(node, list):
        return tuple(_expression_key(item) for item in node)
    if isinstance(node, N.Node):
        return (type(node), tuple(_expression_key(v.lower() if k == "name" else v)
                                  for k, v in vars(node).items() if k not in ("line", "col")))
    return node


def _complementary(items):
    """Detect OR alternatives covering both sides of the same test."""
    seen = set()
    for item in items:
        if isinstance(item, N.Cmp):
            op = {"==": "=", "<>": "!="}.get(item.op, item.op)
            inverse = {"=": "!=", "!=": "=", "<": ">=", ">=": "<", ">": "<=", "<=": ">",
                       "LIKE": "NOT LIKE", "NOT LIKE": "LIKE"}
            key = (_expression_key(item.left), _expression_key(item.right))
            if (key, inverse[op]) in seen:
                return True
            seen.add((key, op))
        elif isinstance(item, (N.InList, N.Between, N.IsNull)):
            key = (type(item), tuple(_expression_key(v) for k, v in vars(item).items()
                                     if k not in ("line", "col", "neg")))
            if (key, not item.neg) in seen:
                return True
            seen.add((key, item.neg))
    keys = {_expression_key(item) for item in items}
    return any(isinstance(item, N.NotOp) and _expression_key(item.operand) in keys
               for item in items)


def _trivial(node):
    if isinstance(node, N.BoolOp):
        return (any(_trivial(item) for item in node.items)
                or (node.op == "OR" and _complementary(node.items)))
    if isinstance(node, N.NotOp):
        return _trivial(node.operand)
    if not N.iter_columns(node):
        return True
    if isinstance(node, N.Cmp):
        return _expression_key(node.left) == _expression_key(node.right)
    if isinstance(node, N.InList):
        return _expression_key(node.operand) in _expression_key(node.items)
    if isinstance(node, N.Between):
        return _expression_key(node.operand) == _expression_key(node.lo) == _expression_key(node.hi)
    return False


def run_v1(task: dict, bundle: dict, criteria: list, dictionary) -> Verdict:
    verdict = Verdict("V1")
    assertion_names = ("VAR.IN_T3", "CODE.DOMAIN", "CODE.VERSION_GUARD",
                       "CODE.SYNTAX", "COVERAGE.CRITERIA")
    task = task if isinstance(task, dict) else {}
    sql = task.get("t4_sql") or ""
    if not sql:
        for name in assertion_names:
            verdict.add(name, "skip", "no T4 SQL in this task")
        return verdict
    query, errors, _ = parse_sql(sql)
    if errors:
        for name in assertion_names:
            verdict.add(name, "skip", "SQL did not parse; V1 not applicable")
        return verdict

    variables = bundle.get("variables") if isinstance(bundle, dict) else []
    bundle_names = {v["sql_name"].lower() for v in variables or []
                    if isinstance(v, dict) and isinstance(v.get("sql_name"), str)}
    lookup = {}
    for var in (dictionary.variables if dictionary else []):
        lookup[var.sql_name.lower()] = var
        lookup.setdefault(var.name.lower(), var)

    columns = []

    def collect(node):
        for col in N.iter_columns(node):
            key = col.name.lower()
            if key not in columns:
                columns.append(key)

    for cte in query.ctes:
        if cte.select is None:
            continue
        collect(cte.select.where)
        collect(cte.select.cols)
    if query.final is not None:
        collect(query.final.where)
        collect(query.final.cols)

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
    wheres = []
    for cte in query.ctes:
        if cte.select is not None:
            wheres.append(cte.select.where)
    if query.final is not None:
        wheres.append(query.final.where)
    for where in wheres:
        for pred in N.iter_predicates(where):
            for col_name, lit in _predicate_literals(pred) or []:
                var = _var_for(col_name, lookup)
                if var is None or lit is None:
                    continue
                where_info = {"column": var.sql_name, "value": lit.value, "line": lit.line}
                if lit.kind == "str" and lit.value != lit.value.strip():
                    violations["CODE.SYNTAX"].append(
                        {**where_info, "message": "literal has leading/trailing whitespace"})
                if lit.kind == "str" and not str(lit.value).strip():
                    violations["CODE.SYNTAX"].append(
                        {**where_info, "message": "empty string literal"})
                if _zero_padded_codes(var) and lit.kind == "num":
                    violations["CODE.VERSION_GUARD"].append({
                        **where_info,
                        "message": f"unquoted number on zero-padded code column; use '{int(lit.value):03d}'",
                    })
                era = ERA_RE.search(var.name)
                if era and lit.kind == "str" and lit.value and lit.value[0].isalpha() \
                        and var.domain_type in ("numeric", "mixed") and var.code_ranges:
                    violations["CODE.VERSION_GUARD"].append({
                        **where_info,
                        "message": f"value shape does not match the {era.group(1)} code list",
                    })
                if var.dtype == "numeric" and lit.kind == "str" and _numeric(lit.value) is None:
                    violations["CODE.SYNTAX"].append(
                        {**where_info, "message": "non-numeric value on a numeric variable"})
                    continue
                # A wildcard pattern is not a literal domain code.
                if (isinstance(pred, N.Cmp) and pred.op in ("LIKE", "NOT LIKE")
                        and pred.right is lit and lit.kind == "str"
                        and ("%" in lit.value or "_" in lit.value)):
                    unverified.add(var.sql_name)
                    continue
                state = _domain_state(var, lit)
                if state is None:
                    unverified.add(var.sql_name)
                elif state is False:
                    hint = _hint(var)
                    violations["CODE.DOMAIN"].append(
                        {**where_info, "message": f"value not in dictionary domain{hint}"})

    domain_items = violations["CODE.DOMAIN"]
    if domain_items:
        first = domain_items[0]
        extra = {"violations": domain_items[:8]}
        if unverified:
            extra["unverified"] = sorted(unverified)
        verdict.add("CODE.DOMAIN", "fail", _first_message(first),
                    code="CODE.DOMAIN", **extra)
    elif unverified:
        verdict.add("CODE.DOMAIN", "warn",
                    "domain unverified for: " + ", ".join(sorted(unverified)),
                    code="DICT.UNVERIFIED_DOMAIN", unverified=sorted(unverified))
    else:
        verdict.add("CODE.DOMAIN", "pass", "no violations")

    for name in ("CODE.VERSION_GUARD", "CODE.SYNTAX"):
        items = violations[name]
        if items:
            verdict.add(name, "fail", _first_message(items[0]),
                        code=name, violations=items[:8])
        else:
            verdict.add(name, "pass", "no violations")

    tags = [c.tag for c in query.ctes if c.tag]
    expected = [c["id"] for c in criteria or [] if isinstance(c, dict) and c.get("id")]
    missing = [c for c in expected if c not in tags]
    extra = [t for t in tags if t not in expected]
    duplicates = sorted({t for t in tags if tags.count(t) > 1})
    trivial = [
        c.name for c in query.ctes
        if not c.tag or c.select is None or _trivial(c.select.where)
    ]
    problems = []
    if missing:
        problems.append(f"missing tags {missing}")
    if extra:
        problems.append(f"unexpected tags {extra}")
    if duplicates:
        problems.append(f"duplicate tags {duplicates}")
    if trivial:
        problems.append(f"empty/trivial WHERE in {trivial}")
    if problems:
        verdict.add("COVERAGE.CRITERIA", "fail", "; ".join(problems),
                    code="COVERAGE.CRITERIA", missing=missing, extra=extra,
                    duplicates=duplicates, trivial=trivial)
    else:
        verdict.add("COVERAGE.CRITERIA", "pass", f"{len(expected)} criteria covered by tags")
    return verdict


def _hint(var) -> str:
    domain = var.domain or {}
    values = [str(v) for v in (domain.get("values") or [])][:6]
    ranges = domain.get("ranges") or []
    bits = []
    if values:
        bits.append("values " + "/".join(values))
    if ranges:
        bits.append("ranges " + ", ".join(f"{lo}-{hi}" for lo, hi in ranges))
    return " (" + "; ".join(bits) + ")" if bits else ""
