"""AST for the T4 SQL subset.

Line/col are carried on every node so verifier findings can point at the exact
place in the generated SQL. Nodes are intentionally shallow: the subset has no
joins, subqueries, group-by or set operations, which keeps the static checks in
V1 honest.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Node:
    line: int = 0
    col: int = 0


@dataclass
class Col(Node):
    name: str = ""


@dataclass
class Lit(Node):
    value: Any = None
    kind: str = "num"  # num | str | null


@dataclass
class Bin(Node):
    op: str = ""
    left: Node = None
    right: Node = None


@dataclass
class Neg(Node):
    operand: Node = None


@dataclass
class Func(Node):
    name: str = ""
    args: list = field(default_factory=list)


@dataclass
class Cmp(Node):
    op: str = ""
    left: Node = None
    right: Node = None


@dataclass
class InList(Node):
    operand: Node = None
    items: list = field(default_factory=list)
    neg: bool = False


@dataclass
class Between(Node):
    operand: Node = None
    lo: Node = None
    hi: Node = None
    neg: bool = False


@dataclass
class IsNull(Node):
    operand: Node = None
    neg: bool = False


@dataclass
class BoolOp(Node):
    op: str = "AND"  # AND | OR
    items: list = field(default_factory=list)


@dataclass
class NotOp(Node):
    operand: Node = None


@dataclass
class Select:
    cols: Any = None  # "*" or list[Node]
    source: str = ""
    where: Any = None
    line: int = 0


@dataclass
class Cte:
    name: str = ""
    tag: Any = None  # "INC-3" | "EXC-1" | None
    select: Select = None
    line: int = 0


@dataclass
class Query:
    ctes: list = field(default_factory=list)
    final: Select = None
    line: int = 0


def iter_columns(node, out=None) -> list:
    """Collect every Col node, in source order."""
    if out is None:
        out = []
    if node is None:
        return out
    if isinstance(node, Col):
        out.append(node)
    elif isinstance(node, (Cmp, Bin)):
        iter_columns(node.left, out)
        iter_columns(node.right, out)
    elif isinstance(node, InList):
        iter_columns(node.operand, out)
        for item in node.items:
            iter_columns(item, out)
    elif isinstance(node, Between):
        iter_columns(node.operand, out)
        iter_columns(node.lo, out)
        iter_columns(node.hi, out)
    elif isinstance(node, IsNull):
        iter_columns(node.operand, out)
    elif isinstance(node, (BoolOp,)):
        for item in node.items:
            iter_columns(item, out)
    elif isinstance(node, (NotOp, Neg)):
        iter_columns(node.operand, out)
    elif isinstance(node, Func):
        for arg in node.args:
            iter_columns(arg, out)
    elif isinstance(node, list):
        for item in node:
            iter_columns(item, out)
    return out


def iter_predicates(node, out=None) -> list:
    """Collect leaf predicates (Cmp / InList / Between / IsNull)."""
    if out is None:
        out = []
    if node is None:
        return out
    if isinstance(node, (Cmp, InList, Between, IsNull)):
        out.append(node)
        return out
    if isinstance(node, Bin):
        iter_predicates(node.left, out)
        iter_predicates(node.right, out)
    elif isinstance(node, BoolOp):
        for item in node.items:
            iter_predicates(item, out)
    elif isinstance(node, (NotOp, Neg)):
        iter_predicates(node.operand, out)
    elif isinstance(node, Func):
        for arg in node.args:
            iter_predicates(arg, out)
    elif isinstance(node, list):
        for item in node:
            iter_predicates(item, out)
    return out
