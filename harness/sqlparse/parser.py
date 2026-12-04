"""Recursive-descent parser for the T4 SQL subset (contract §2.3)."""
from __future__ import annotations

import re

from . import nodes as N
from .lexer import Lexer

TAG_RE = re.compile(r"@criterion\s*:\s*(INC|EXC)\s*-\s*(\d+)", re.IGNORECASE)
CMP_OPS = {"=", "==", "!=", "<>", "<", "<=", ">", ">="}
FUNC_WHITELIST = {"julianday", "date"}


class ParseError(Exception):
    def __init__(self, code: str, message: str, line: int = 0, col: int = 0):
        super().__init__(f"{code}: {message} ({line}:{col})")
        self.code = code
        self.message = message
        self.line = line
        self.col = col

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "line": self.line, "col": self.col}


class Parser:
    def __init__(self, src: str):
        self.src = src
        self.tokens = Lexer(src).run()
        self.pos = 0
        self.errors = []
        self.warnings = []
        self.pending_tag = None

    # ---------------------------------------------------------------- helpers
    def peek(self, k: int = 0):
        idx = min(self.pos + k, len(self.tokens) - 1)
        return self.tokens[idx]

    def advance(self):
        tok = self.peek()
        if tok.kind != "eof":
            self.pos += 1
        return tok

    def at(self, kind: str, value: str = None) -> bool:
        tok = self.peek()
        if tok.kind != kind:
            return False
        return value is None or tok.value.upper() == value.upper()

    def error(self, code: str, message: str, tok=None) -> None:
        tok = tok or self.peek()
        self.errors.append({"code": code, "message": message, "line": tok.line, "col": tok.col})

    def skip_comments(self) -> None:
        while self.peek().kind == "comment":
            tok = self.advance()
            body = tok.value.strip()
            body = re.sub(r"^/\*|\*/$", "", body).strip()
            body = re.sub(r"^--", "", body).strip()
            match = TAG_RE.search(body)
            if match:
                self.pending_tag = f"{match.group(1).upper()}-{int(match.group(2))}"
            elif body:
                self.error("PARSE.PROSE", f"comment is not a criterion tag: {body[:60]!r}", tok)

    def expect(self, kind: str, value: str = None, code: str = "PARSE.SYNTAX"):
        if self.at(kind, value):
            return self.advance()
        self.error(code, f"expected {value or kind}, got {self.peek().value!r}")
        return None

    # ------------------------------------------------------------------ entry
    def parse(self) -> N.Query:
        query = N.Query(line=1)
        self.skip_comments()
        if self.at("keyword", "WITH"):
            self.advance()
            self._parse_ctes(query)
        self.skip_comments()
        query.final = self._parse_select()
        self.skip_comments()
        if self.at("punct", ";"):
            self.advance()
        elif self.peek().kind != "eof":
            self.error("PARSE.SYNTAX", f"expected ';' at end of statement, got {self.peek().value!r}")
        self.skip_comments()
        if self.peek().kind != "eof":
            self.error("PARSE.STATEMENT_COUNT", "only a single statement is allowed")
        return query

    def _parse_ctes(self, query: N.Query) -> None:
        while True:
            self.skip_comments()
            name_tok = self.peek()
            if name_tok.kind != "ident":
                self.error("PARSE.SYNTAX", f"expected CTE name, got {name_tok.value!r}")
                return
            self.advance()
            self.skip_comments()
            name_tag = self.pending_tag
            self.expect("keyword", "AS")
            self.skip_comments()
            if self.at("punct", "("):
                self.advance()
            else:
                self.error("PARSE.SYNTAX", "expected '(' after AS")
            self.skip_comments()
            tag = self.pending_tag or name_tag
            self.pending_tag = None
            select = self._parse_select()
            self.skip_comments()
            if self.at("punct", ")"):
                self.advance()
            else:
                self.error("PARSE.SYNTAX", "missing ')' after CTE body")
            query.ctes.append(N.Cte(name=name_tok.value, tag=tag, select=select, line=name_tok.line))
            self.skip_comments()
            if self.at("punct", ","):
                self.advance()
                continue
            return

    # ---------------------------------------------------------------- selects
    def _parse_select(self) -> N.Select:
        line = self.peek().line
        sel = N.Select(line=line)
        if not self.at("keyword", "SELECT"):
            self.error("PARSE.SYNTAX", f"expected SELECT, got {self.peek().value!r}")
            return sel
        self.advance()
        if self.at("op", "*"):
            self.advance()
            sel.cols = "*"
        else:
            cols = [self._expr(0)]
            while self.at("punct", ","):
                self.advance()
                cols.append(self._expr(0))
            sel.cols = cols
        self.expect("keyword", "FROM")
        if self.peek().kind == "ident":
            sel.source = self.advance().value
        else:
            self.error("PARSE.SYNTAX", f"expected table name, got {self.peek().value!r}")
        self.skip_comments()
        if self.at("keyword", "WHERE"):
            self.advance()
            self.skip_comments()
            sel.where = self._expr(0)
        return sel

    # ------------------------------------------------------------ expressions
    PREC = {"OR": 1, "AND": 2, "NOT": 3, "CMP": 4, "BETWEEN": 4, "IN": 4, "IS": 4,
            "+": 5, "-": 5, "*": 6, "/": 6}

    def _expr(self, min_prec: int):
        left = self._prefix()
        while True:
            tok = self.peek()
            if tok.kind == "comment":
                self.skip_comments()
                tok = self.peek()
            op = self._infix_op(tok)
            if op is None:
                break
            prec = 4 if op in CMP_OPS else self.PREC.get(op, 0)
            if prec < min_prec:
                break
            if op == "AND" or op == "OR":
                self.advance()
                right = self._expr(prec + 1)
                if isinstance(left, N.BoolOp) and left.op == op:
                    left.items.append(right)
                else:
                    left = N.BoolOp(op=op, items=[left, right], line=tok.line, col=tok.col)
            elif op == "NOT_TEST":
                self.advance()  # NOT
                op_tok = self.advance()  # IN / BETWEEN
                left = self._membership(left, op_tok, neg=True)
            elif op in ("IN", "BETWEEN"):
                self.advance()
                left = self._membership(left, tok)
            elif op == "IS":
                self.advance()
                neg = False
                if self.at("keyword", "NOT"):
                    neg = True
                    self.advance()
                self.expect("keyword", "NULL")
                left = N.IsNull(operand=left, neg=neg, line=tok.line, col=tok.col)
            elif op in CMP_OPS:
                self.advance()
                right = self._expr(prec + 1)
                left = N.Cmp(op=op, left=left, right=right, line=tok.line, col=tok.col)
            else:  # arithmetic
                self.advance()
                right = self._expr(prec + 1)
                left = N.Bin(op=op, left=left, right=right, line=tok.line, col=tok.col)
        return left

    def _infix_op(self, tok) -> "str | None":
        if tok.kind == "keyword":
            word = tok.value.upper()
            if word in ("AND", "OR"):
                return word
            if word == "IN":
                return "IN"
            if word == "BETWEEN":
                return "BETWEEN"
            if word == "IS":
                return "IS"
            if word == "NOT":
                nxt = self.peek(1)
                if nxt.kind == "keyword" and nxt.value.upper() in ("IN", "BETWEEN"):
                    return "NOT_TEST"
            return None
        if tok.kind == "op" and tok.value in CMP_OPS:
            return tok.value
        if tok.kind == "op" and tok.value in ("+", "-", "*", "/"):
            return tok.value
        return None

    def _membership(self, left, op_tok, neg: bool = False):
        word = op_tok.value.upper()
        if word == "IN":
            items = self._in_list()
            return N.InList(operand=left, items=items, neg=neg, line=op_tok.line, col=op_tok.col)
        # BETWEEN
        lo = self._expr(5)
        self.expect("keyword", "AND")
        hi = self._expr(5)
        return N.Between(operand=left, lo=lo, hi=hi, neg=neg, line=op_tok.line, col=op_tok.col)

    def _in_list(self) -> list:
        items = []
        if not self.at("punct", "("):
            self.error("PARSE.SYNTAX", "expected '(' after IN")
            return items
        self.advance()
        guard = 0
        while guard < 500:
            guard += 1
            tok = self.peek()
            if tok.kind == "eof":
                self.error("PARSE.SYNTAX", "unterminated IN list")
                break
            if tok.kind == "ellipsis":
                self.error("PARSE.ELLIPSIS", "ellipsis is not allowed; list every value or use BETWEEN", tok)
                self.advance()
                continue
            if self.at("punct", ")"):
                self.advance()
                break
            if self.at("punct", ","):
                self.advance()
                continue
            items.append(self._expr(5))
            if self.at("punct", ","):
                self.advance()
        return items

    def _prefix(self):
        tok = self.peek()
        if tok.kind == "comment":
            self.skip_comments()
            tok = self.peek()
        if tok.kind == "num":
            self.advance()
            raw = tok.value
            value = float(raw) if "." in raw else int(raw)
            return N.Lit(value=value, kind="num", line=tok.line, col=tok.col)
        if tok.kind == "str":
            self.advance()
            return N.Lit(value=tok.value, kind="str", line=tok.line, col=tok.col)
        if tok.kind == "keyword" and tok.value.upper() == "NOT":
            self.advance()
            return N.NotOp(operand=self._expr(4), line=tok.line, col=tok.col)
        if tok.kind == "op" and tok.value == "-":
            self.advance()
            return N.Neg(operand=self._expr(7), line=tok.line, col=tok.col)
        if tok.kind == "punct" and tok.value == "(":
            self.advance()
            inner = self._expr(0)
            self.expect("punct", ")")
            return inner
        if tok.kind == "ident":
            self.advance()
            if self.at("punct", "("):
                self.advance()
                args = []
                while not self.at("punct", ")") and self.peek().kind != "eof":
                    args.append(self._expr(0))
                    if self.at("punct", ","):
                        self.advance()
                    else:
                        break
                self.expect("punct", ")")
                return N.Func(name=tok.value, args=args, line=tok.line, col=tok.col)
            return N.Col(name=tok.value, line=tok.line, col=tok.col)
        if tok.kind == "keyword" and tok.value.upper() == "NULL":
            self.advance()
            return N.Lit(value=None, kind="null", line=tok.line, col=tok.col)
        self.error("PARSE.SYNTAX", f"unexpected token {tok.value!r}")
        self.advance()
        return N.Lit(value=None, kind="null", line=tok.line, col=tok.col)


def parse_sql(src: str) -> "tuple[N.Query, list, list]":
    """Parse one statement; returns (query, errors, warnings).

    Errors are dicts because they cross the JSON boundary of the episode file.
    """
    parser = Parser(src)
    query = parser.parse()
    return query, parser.errors, parser.warnings
