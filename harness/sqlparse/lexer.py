"""Hand-written lexer for the T4 SQL subset."""
from __future__ import annotations

KEYWORDS = {
    "WITH", "AS", "SELECT", "FROM", "WHERE", "AND", "OR", "NOT",
    "LIKE", "DISTINCT", "IN", "BETWEEN", "IS", "NULL", "TRUE", "FALSE",
}

OPERATORS = ["!=", "<>", "<=", ">=", "==", "=", "<", ">", "+", "-", "*", "/"]
PUNCT = {"(": "(", ")": ")", ",": ",", ";": ";"}
ELLIPSIS = {"...", "\u2026", ".."}


class Token:
    __slots__ = ("kind", "value", "line", "col")

    def __init__(self, kind: str, value: str, line: int, col: int):
        self.kind = kind
        self.value = value
        self.line = line
        self.col = col

    def is_kw(self, *names: str) -> bool:
        return self.kind == "keyword" and self.value.upper() in names

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{self.kind}:{self.value!r}@{self.line}:{self.col}"


class Lexer:
    def __init__(self, src: str):
        self.src = src
        self.i = 0
        self.line = 1
        self.line_start = 0

    @property
    def col(self) -> int:
        return self.i - self.line_start + 1

    def error(self, kind: str = "unknown") -> "Token":
        return Token(kind, self.src[self.i], self.line, self.col)

    def run(self) -> list:
        src = self.src
        n = len(src)
        out = []
        while self.i < n:
            ch = src[self.i]
            if ch in " \t\r":
                self.i += 1
                continue
            if ch == "\n":
                self.i += 1
                self.line += 1
                self.line_start = self.i
                continue
            nxt = src[self.i + 1] if self.i + 1 < n else ""
            if ch == "-" and nxt == "-":
                start, line, col = self.i, self.line, self.col
                while self.i < n and src[self.i] != "\n":
                    self.i += 1
                out.append(Token("comment", src[start:self.i], line, col))
                continue
            if ch == "/" and nxt == "*":
                start, line, col = self.i, self.line, self.col
                end = src.find("*/", self.i + 2)
                if end == -1:
                    out.append(Token("unknown", src[self.i:], line, col))
                    self.i = n
                else:
                    text = src[self.i:end + 2]
                    out.append(Token("comment", text, line, col))
                    self.i = end + 2
                continue
            if ch in ("'", '"'):
                line, col = self.line, self.col
                self.i += 1
                buf = []
                while self.i < n:
                    c = src[self.i]
                    self.i += 1
                    if c == ch:
                        if self.i < n and src[self.i] == ch:
                            self.i += 1
                        else:
                            kind = "ident" if ch == '"' else "str"
                            out.append(Token(kind, "".join(buf), line, col))
                            break
                    if c == "\n":
                        self.line += 1
                        self.line_start = self.i
                    buf.append(c)
                else:
                    out.append(Token("unknown", "unterminated quote", line, col))
                continue
            if src.startswith("...", self.i) or src.startswith("\u2026", self.i):
                width = 3 if src.startswith("...", self.i) else 1
                out.append(Token("ellipsis", src[self.i:self.i + width], self.line, self.col))
                self.i += width
                continue
            if ch.isdigit():
                start, line, col = self.i, self.line, self.col
                while self.i < n and (src[self.i].isdigit() or src[self.i] == "."):
                    if src[self.i] == "." and src.startswith("..", self.i):
                        break
                    self.i += 1
                out.append(Token("num", src[start:self.i], line, col))
                continue
            if ch.isalpha() or ch == "_":
                start, line, col = self.i, self.line, self.col
                while self.i < n and (src[self.i].isalnum() or src[self.i] == "_"):
                    self.i += 1
                word = src[start:self.i]
                out.append(Token("keyword" if word.upper() in KEYWORDS else "ident", word, line, col))
                continue
            matched = None
            for op in OPERATORS:
                if src.startswith(op, self.i):
                    matched = op
                    break
            if matched:
                out.append(Token("op", matched, self.line, self.col))
                self.i += len(matched)
                continue
            if ch in PUNCT:
                out.append(Token("punct", PUNCT[ch], self.line, self.col))
                self.i += 1
                continue
            out.append(self.error())
            self.i += 1
        out.append(Token("eof", "", self.line, self.col))
        return out
