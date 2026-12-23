"""Minimal genuine IEC 61131-3 Structured Text lexer, parser, and evaluator.

Parses and executes the actual ``.st`` files in ``challenge/plc/twincat/``
without duplicating any safety-gate logic in Python. Supports:
  - ``VAR_GLOBAL [CONSTANT]``, ``FUNCTION_BLOCK``, ``PROGRAM``
  - ``VAR_INPUT``, ``VAR_OUTPUT``, ``VAR_IN_OUT``, ``VAR``, ``VAR CONSTANT``,
    ``VAR_TEMP``, ``VAR_EXTERNAL``
  - ``BOOL``, ``INT``, ``DINT``, ``UDINT``, ``REAL``, ``LREAL``, ``TIME``,
    fixed-bounds ``ARRAY[lo..hi] OF <type>``, and FB instances
  - ``IF/ELSIF/ELSE``, ``CASE ... ELSE``, ``FOR ... TO ... [BY ...] DO``,
    ``WHILE``, ``EXIT``, FB calls with ``:=`` and ``=>`` bindings
  - IEEE-754 ``NaN`` semantics for comparisons (``NaN`` comparisons are FALSE,
    ``<>`` is TRUE)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import struct
from typing import Any


class STInterpreterError(Exception):
    """Base error for ST lexing, parsing, and execution."""


class STSyntaxError(STInterpreterError):
    """Raised when unsupported or malformed ST syntax is encountered."""


class STRuntimeError(STInterpreterError):
    """Raised on ST runtime errors (bounds, unknown symbol, infinite loop)."""


# ---------------------------------------------------------------------------
# Lexer
# ---------------------------------------------------------------------------

KEYWORDS = {
    "PROGRAM", "END_PROGRAM", "FUNCTION_BLOCK", "END_FUNCTION_BLOCK",
    "VAR_GLOBAL", "VAR_INPUT", "VAR_OUTPUT", "VAR_IN_OUT", "VAR_TEMP",
    "VAR_EXTERNAL", "VAR", "END_VAR", "CONSTANT", "ARRAY", "OF",
    "IF", "THEN", "ELSIF", "ELSE", "END_IF",
    "CASE", "END_CASE",
    "FOR", "TO", "BY", "DO", "END_FOR",
    "WHILE", "END_WHILE", "EXIT",
    "AND", "OR", "XOR", "NOT", "MOD",
    "TRUE", "FALSE",
}

MULTI_OPS = (":=", "=>", "<=", ">=", "<>", "**", "..")
SINGLE_OPS = set("=<>+-*/()[],.;:")

_TIME_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(MS|S|M|H|D)", re.I)


@dataclass(frozen=True)
class Token:
    """One lexical token with source location."""

    kind: str
    value: Any
    file: str
    line: int
    col: int


def _parse_time_literal(text: str, file: str, line: int, col: int) -> int:
    body = text.split("#", 1)[1]
    pos = 0
    total_ms = 0.0
    for m in _TIME_PART_RE.finditer(body):
        if m.start() != pos:
            raise STSyntaxError(f"{file}:{line}:{col}: invalid TIME literal {text!r}")
        pos = m.end()
        num = float(m.group(1))
        unit = m.group(2).upper()
        scale = {"MS": 1.0, "S": 1000.0, "M": 60000.0, "H": 3600000.0, "D": 86400000.0}[unit]
        total_ms += num * scale
    if pos != len(body) or pos == 0:
        raise STSyntaxError(f"{file}:{line}:{col}: invalid TIME literal {text!r}")
    return int(round(total_ms))


def tokenize(source: str, filename: str = "<memory>") -> list[Token]:
    """Lex ST source into tokens, skipping comments and TwinCAT pragmas."""
    tokens: list[Token] = []
    i = 0
    n = len(source)
    line = 1
    col = 1

    def advance(count: int = 1) -> None:
        nonlocal i, line, col
        for _ in range(count):
            if source[i] == "\n":
                line += 1
                col = 1
            else:
                col += 1
            i += 1

    while i < n:
        ch = source[i]
        if ch.isspace():
            advance()
            continue

        # Comments and pragmas
        two = source[i : i + 2]
        if two == "//":
            while i < n and source[i] != "\n":
                advance()
            continue
        if two in ("(*", "/*"):
            close = "*)" if two == "(*" else "*/"
            start_line, start_col = line, col
            advance(2)
            while i < n and source[i : i + 2] != close:
                advance()
            if i >= n:
                raise STSyntaxError(f"{filename}:{start_line}:{start_col}: unterminated comment")
            advance(2)
            continue
        if ch == "{":
            start_line, start_col = line, col
            advance()
            while i < n and source[i] != "}":
                advance()
            if i >= n:
                raise STSyntaxError(f"{filename}:{start_line}:{start_col}: unterminated pragma")
            advance()
            continue

        start_line, start_col = line, col

        # String literal
        if ch in ("'", '"'):
            quote = ch
            advance()
            chars: list[str] = []
            while i < n and source[i] != quote:
                if source[i] == "$" and i + 1 < n:
                    advance()
                chars.append(source[i])
                advance()
            if i >= n:
                raise STSyntaxError(f"{filename}:{start_line}:{start_col}: unterminated string")
            advance()
            tokens.append(Token("STRING", "".join(chars), filename, start_line, start_col))
            continue

        # Multi-char operators
        matched_multi = False
        for op in MULTI_OPS:
            if source.startswith(op, i):
                tokens.append(Token(op, op, filename, start_line, start_col))
                advance(len(op))
                matched_multi = True
                break
        if matched_multi:
            continue

        # Numbers (including 16#..., 2#..., 8#..., floats with E/e)
        if ch.isdigit():
            m_base = re.match(r"(2|8|16)#([0-9A-Fa-f_]+)", source[i:])
            if m_base:
                base = int(m_base.group(1))
                val = int(m_base.group(2).replace("_", ""), base)
                tokens.append(Token("INT", val, filename, start_line, start_col))
                advance(len(m_base.group(0)))
                continue
            m_num = re.match(r"\d+(?:_\d+)*(?:\.\d+(?:_\d+)*(?:[Ee][+-]?\d+)?|[Ee][+-]?\d+)?", source[i:])
            assert m_num is not None
            raw_num = m_num.group(0)
            # Avoid consuming trailing '.' of '..' range operator
            if raw_num.endswith("."):
                raw_num = raw_num[:-1]
            clean = raw_num.replace("_", "")
            if "." in clean or "e" in clean.lower():
                tokens.append(Token("REAL", float(clean), filename, start_line, start_col))
            else:
                tokens.append(Token("INT", int(clean), filename, start_line, start_col))
            advance(len(raw_num))
            continue

        # Identifiers, keywords, TIME literals, typed literals
        if ch.isalpha() or ch == "_":
            m_time = re.match(r"(?:T|TIME)#[0-9A-Za-z_.]+", source[i:], re.I)
            if m_time:
                val_ms = _parse_time_literal(m_time.group(0), filename, start_line, start_col)
                tokens.append(Token("TIME", val_ms, filename, start_line, start_col))
                advance(len(m_time.group(0)))
                continue
            m_id = re.match(r"[A-Za-z_][A-Za-z0-9_]*", source[i:])
            assert m_id is not None
            ident = m_id.group(0)
            advance(len(ident))
            upper = ident.upper()
            if i < n and source[i] == "#":
                # Typed literal e.g. LREAL#1.0 or DINT#5
                advance()
                m_val = re.match(r"[+-]?\d+(?:\.\d+)?(?:[Ee][+-]?\d+)?", source[i:])
                if not m_val:
                    raise STSyntaxError(f"{filename}:{start_line}:{start_col}: invalid typed literal {ident}#")
                vraw = m_val.group(0)
                advance(len(vraw))
                if upper in ("REAL", "LREAL"):
                    tokens.append(Token("REAL", float(vraw), filename, start_line, start_col))
                else:
                    tokens.append(Token("INT", int(vraw), filename, start_line, start_col))
                continue
            if upper == "TRUE":
                tokens.append(Token("BOOL", True, filename, start_line, start_col))
            elif upper == "FALSE":
                tokens.append(Token("BOOL", False, filename, start_line, start_col))
            elif upper in KEYWORDS:
                tokens.append(Token(upper, upper, filename, start_line, start_col))
            else:
                tokens.append(Token("IDENT", ident, filename, start_line, start_col))
            continue

        if ch in SINGLE_OPS:
            tokens.append(Token(ch, ch, filename, start_line, start_col))
            advance()
            continue

        raise STSyntaxError(f"{filename}:{start_line}:{start_col}: unexpected character {ch!r}")

    tokens.append(Token("EOF", "", filename, line, col))
    return tokens


# ---------------------------------------------------------------------------
# AST Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TypeSpec:
    """Declared ST type."""

    name: str  # upper-cased scalar/FB type name, or "ARRAY"
    array_lo: int | None = None
    array_hi: int | None = None
    elem_type: TypeSpec | None = None


@dataclass(frozen=True)
class VarDecl:
    """Single variable declaration."""

    name: str
    section: str
    type_spec: TypeSpec
    constant: bool = False
    init_expr: Any = None


@dataclass(frozen=True)
class FBDef:
    """Parsed FUNCTION_BLOCK or PROGRAM definition."""

    kind: str  # "FUNCTION_BLOCK" or "PROGRAM"
    name: str
    vars: list[VarDecl]
    body: list[Any]


@dataclass(frozen=True)
class LiteralExpr:
    value: Any


@dataclass(frozen=True)
class ArrayLiteralExpr:
    elements: list[Any]


@dataclass(frozen=True)
class LValue:
    """Assignable target or read reference: a, a[i], a.b, a.b[i]."""

    parts: list[tuple[str, Any | None]]  # list of (attr_name, index_expr_or_none)


@dataclass(frozen=True)
class UnaryExpr:
    op: str
    operand: Any


@dataclass(frozen=True)
class BinaryExpr:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class CallExpr:
    func_name: str
    args: list[Any]


@dataclass(frozen=True)
class AssignStmt:
    target: LValue
    expr: Any
    line: int


@dataclass(frozen=True)
class FBCallStmt:
    instance: LValue
    in_bindings: list[tuple[str, Any]]
    out_bindings: list[tuple[str, LValue]]
    line: int


@dataclass(frozen=True)
class IfStmt:
    branches: list[tuple[Any, list[Any]]]
    else_body: list[Any]


@dataclass(frozen=True)
class CaseArm:
    labels: list[tuple[Any, Any | None]]  # (val_expr, optional_end_expr)
    body: list[Any]


@dataclass(frozen=True)
class CaseStmt:
    selector: Any
    arms: list[CaseArm]
    else_body: list[Any]


@dataclass(frozen=True)
class ForStmt:
    var_name: str
    start_expr: Any
    end_expr: Any
    by_expr: Any | None
    body: list[Any]


@dataclass(frozen=True)
class WhileStmt:
    cond: Any
    body: list[Any]
    line: int


@dataclass(frozen=True)
class ExitStmt:
    pass


# ---------------------------------------------------------------------------
# Recursive-Descent Parser
# ---------------------------------------------------------------------------

class Parser:
    """Recursive-descent parser for the ST subset."""

    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def match(self, *kinds: str) -> Token | None:
        tok = self.peek()
        if tok.kind in kinds:
            self.pos += 1
            return tok
        return None

    def expect(self, kind: str, msg: str = "") -> Token:
        tok = self.peek()
        if tok.kind != kind:
            detail = f" ({msg})" if msg else ""
            raise STSyntaxError(
                f"{tok.file}:{tok.line}:{tok.col}: expected {kind}{detail}, got {tok.kind} ({tok.value!r})"
            )
        self.pos += 1
        return tok

    def parse_file(self) -> tuple[list[VarDecl], list[FBDef]]:
        globals_list: list[VarDecl] = []
        pous: list[FBDef] = []
        while self.peek().kind != "EOF":
            tok = self.peek()
            if tok.kind == "VAR_GLOBAL":
                globals_list.extend(self.parse_var_block("VAR_GLOBAL"))
            elif tok.kind in ("FUNCTION_BLOCK", "PROGRAM"):
                pous.append(self.parse_pou())
            else:
                raise STSyntaxError(
                    f"{tok.file}:{tok.line}:{tok.col}: unexpected top-level token {tok.kind} ({tok.value!r})"
                )
        return globals_list, pous

    def parse_pou(self) -> FBDef:
        head = self.expect(self.peek().kind)
        kind = head.kind
        end_kind = "END_FUNCTION_BLOCK" if kind == "FUNCTION_BLOCK" else "END_PROGRAM"
        name = self.expect("IDENT", f"{kind} name").value
        vars_list: list[VarDecl] = []
        while self.peek().kind in (
            "VAR_INPUT", "VAR_OUTPUT", "VAR_IN_OUT", "VAR_TEMP", "VAR_EXTERNAL", "VAR"
        ):
            vars_list.extend(self.parse_var_block(self.peek().kind))
        body = self.parse_stmt_list(stop_kinds={end_kind})
        self.expect(end_kind)
        self.match(";")
        return FBDef(kind=kind, name=name, vars=vars_list, body=body)

    def parse_var_block(self, expected_section: str) -> list[VarDecl]:
        self.expect(expected_section)
        is_const = bool(self.match("CONSTANT"))
        decls: list[VarDecl] = []
        while self.peek().kind != "END_VAR":
            if self.peek().kind == "EOF":
                tok = self.peek()
                raise STSyntaxError(f"{tok.file}:{tok.line}:{tok.col}: missing END_VAR")
            names = [self.expect("IDENT", "variable name").value]
            while self.match(","):
                names.append(self.expect("IDENT", "variable name").value)
            self.expect(":")
            tspec = self.parse_type_spec()
            init_expr = None
            if self.match(":="):
                if self.peek().kind == "[":
                    init_expr = self.parse_array_literal()
                else:
                    init_expr = self.parse_expr()
            self.expect(";")
            for nm in names:
                decls.append(
                    VarDecl(
                        name=nm,
                        section=expected_section,
                        type_spec=tspec,
                        constant=is_const,
                        init_expr=init_expr,
                    )
                )
        self.expect("END_VAR")
        self.match(";")
        return decls

    def parse_type_spec(self) -> TypeSpec:
        if self.match("ARRAY"):
            self.expect("[")
            lo_tok = self.parse_signed_int()
            self.expect("..")
            hi_tok = self.parse_signed_int()
            self.expect("]")
            self.expect("OF")
            elem = self.parse_type_spec()
            return TypeSpec(name="ARRAY", array_lo=lo_tok, array_hi=hi_tok, elem_type=elem)
        tok = self.expect("IDENT", "type name")
        return TypeSpec(name=tok.value.upper())

    def parse_signed_int(self) -> int:
        sign = 1
        if self.match("-"):
            sign = -1
        elif self.match("+"):
            sign = 1
        tok = self.expect("INT", "integer bound")
        return sign * int(tok.value)

    def parse_array_literal(self) -> ArrayLiteralExpr:
        self.expect("[")
        elems: list[Any] = []
        if self.peek().kind != "]":
            elems.append(self.parse_expr())
            while self.match(","):
                elems.append(self.parse_expr())
        self.expect("]")
        return ArrayLiteralExpr(elements=elems)

    def parse_stmt_list(self, stop_kinds: set[str]) -> list[Any]:
        stmts: list[Any] = []
        while self.peek().kind not in stop_kinds and self.peek().kind != "EOF":
            if self.match(";"):
                continue
            stmts.append(self.parse_stmt())
        return stmts

    def parse_stmt(self) -> Any:
        tok = self.peek()
        if tok.kind == "IF":
            return self.parse_if()
        if tok.kind == "CASE":
            return self.parse_case()
        if tok.kind == "FOR":
            return self.parse_for()
        if tok.kind == "WHILE":
            return self.parse_while()
        if tok.kind == "EXIT":
            self.pos += 1
            self.expect(";")
            return ExitStmt()
        if tok.kind == "IDENT":
            lval = self.parse_lvalue()
            if self.match(":="):
                expr = self.parse_expr()
                self.expect(";")
                return AssignStmt(target=lval, expr=expr, line=tok.line)
            if self.match("("):
                in_b, out_b = self.parse_fb_call_args()
                self.expect(")")
                self.expect(";")
                return FBCallStmt(instance=lval, in_bindings=in_b, out_bindings=out_b, line=tok.line)
            raise STSyntaxError(
                f"{tok.file}:{tok.line}:{tok.col}: expected ':=' or '(' after {tok.value!r}"
            )
        raise STSyntaxError(
            f"{tok.file}:{tok.line}:{tok.col}: unsupported statement starting with {tok.kind} ({tok.value!r})"
        )

    def parse_lvalue(self) -> LValue:
        parts: list[tuple[str, Any | None]] = []
        while True:
            name = self.expect("IDENT", "identifier").value
            idx_expr = None
            if self.match("["):
                idx_expr = self.parse_expr()
                self.expect("]")
            parts.append((name, idx_expr))
            if not self.match("."):
                break
        return LValue(parts=parts)

    def parse_fb_call_args(self) -> tuple[list[tuple[str, Any]], list[tuple[str, LValue]]]:
        in_bindings: list[tuple[str, Any]] = []
        out_bindings: list[tuple[str, LValue]] = []
        if self.peek().kind == ")":
            return in_bindings, out_bindings
        while True:
            pin = self.expect("IDENT", "parameter name").value
            if self.match(":="):
                in_bindings.append((pin, self.parse_expr()))
            elif self.match("=>"):
                out_bindings.append((pin, self.parse_lvalue()))
            else:
                tok = self.peek()
                raise STSyntaxError(
                    f"{tok.file}:{tok.line}:{tok.col}: FB call requires named ':=' or '=>' binding"
                )
            if not self.match(","):
                break
        return in_bindings, out_bindings

    def parse_if(self) -> IfStmt:
        self.expect("IF")
        cond = self.parse_expr()
        self.expect("THEN")
        body = self.parse_stmt_list({"ELSIF", "ELSE", "END_IF"})
        branches = [(cond, body)]
        while self.match("ELSIF"):
            econd = self.parse_expr()
            self.expect("THEN")
            ebody = self.parse_stmt_list({"ELSIF", "ELSE", "END_IF"})
            branches.append((econd, ebody))
        else_body: list[Any] = []
        if self.match("ELSE"):
            else_body = self.parse_stmt_list({"END_IF"})
        self.expect("END_IF")
        self.match(";")
        return IfStmt(branches=branches, else_body=else_body)

    def parse_case(self) -> CaseStmt:
        self.expect("CASE")
        selector = self.parse_expr()
        self.expect("OF")
        arms: list[CaseArm] = []
        else_body: list[Any] = []
        while self.peek().kind not in ("ELSE", "END_CASE", "EOF"):
            labels: list[tuple[Any, Any | None]] = []
            while True:
                first = self.parse_expr()
                second = self.parse_expr() if self.match("..") else None
                labels.append((first, second))
                if not self.match(","):
                    break
            self.expect(":")
            arm_body = self._parse_case_arm_body()
            arms.append(CaseArm(labels=labels, body=arm_body))
        if self.match("ELSE"):
            else_body = self.parse_stmt_list({"END_CASE"})
        self.expect("END_CASE")
        self.match(";")
        return CaseStmt(selector=selector, arms=arms, else_body=else_body)

    def _is_case_label_start(self) -> bool:
        """Look ahead to see whether the next tokens form ``<label>[,|..]:``."""
        saved = self.pos
        try:
            if self.peek().kind not in ("INT", "BOOL", "IDENT", "-", "+"):
                return False
            # Scan simple label list until ':' or ';' or statement boundary
            k = 0
            while k < 16:
                t = self.peek(k)
                if t.kind == ":":
                    return True
                if t.kind in (":=", ";", "(", "EOF", "END_CASE", "ELSE", "IF", "CASE", "FOR", "WHILE"):
                    return False
                k += 1
            return False
        finally:
            self.pos = saved

    def _parse_case_arm_body(self) -> list[Any]:
        stmts: list[Any] = []
        while self.peek().kind not in ("ELSE", "END_CASE", "EOF"):
            if self.match(";"):
                continue
            if self._is_case_label_start():
                break
            stmts.append(self.parse_stmt())
        return stmts

    def parse_for(self) -> ForStmt:
        self.expect("FOR")
        var_name = self.expect("IDENT", "loop variable").value
        self.expect(":=")
        start_expr = self.parse_expr()
        self.expect("TO")
        end_expr = self.parse_expr()
        by_expr = self.parse_expr() if self.match("BY") else None
        self.expect("DO")
        body = self.parse_stmt_list({"END_FOR"})
        self.expect("END_FOR")
        self.match(";")
        return ForStmt(var_name=var_name, start_expr=start_expr, end_expr=end_expr, by_expr=by_expr, body=body)

    def parse_while(self) -> WhileStmt:
        tok = self.expect("WHILE")
        cond = self.parse_expr()
        self.expect("DO")
        body = self.parse_stmt_list({"END_WHILE"})
        self.expect("END_WHILE")
        self.match(";")
        return WhileStmt(cond=cond, body=body, line=tok.line)

    # -- Expressions --------------------------------------------------------

    def parse_expr(self) -> Any:
        return self.parse_or()

    def parse_or(self) -> Any:
        expr = self.parse_xor()
        while self.match("OR"):
            expr = BinaryExpr("OR", expr, self.parse_xor())
        return expr

    def parse_xor(self) -> Any:
        expr = self.parse_and()
        while self.match("XOR"):
            expr = BinaryExpr("XOR", expr, self.parse_and())
        return expr

    def parse_and(self) -> Any:
        expr = self.parse_cmp()
        while self.match("AND"):
            expr = BinaryExpr("AND", expr, self.parse_cmp())
        return expr

    def parse_cmp(self) -> Any:
        expr = self.parse_add()
        while self.peek().kind in ("=", "<>", "<", "<=", ">", ">="):
            op = self.tokens[self.pos].kind
            self.pos += 1
            expr = BinaryExpr(op, expr, self.parse_add())
        return expr

    def parse_add(self) -> Any:
        expr = self.parse_mul()
        while self.peek().kind in ("+", "-"):
            op = self.tokens[self.pos].kind
            self.pos += 1
            expr = BinaryExpr(op, expr, self.parse_mul())
        return expr

    def parse_mul(self) -> Any:
        expr = self.parse_unary()
        while self.peek().kind in ("*", "/", "MOD"):
            op = self.tokens[self.pos].kind
            self.pos += 1
            expr = BinaryExpr(op, expr, self.parse_unary())
        return expr

    def parse_unary(self) -> Any:
        if self.match("NOT"):
            return UnaryExpr("NOT", self.parse_unary())
        if self.match("-"):
            return UnaryExpr("-", self.parse_unary())
        if self.match("+"):
            return UnaryExpr("+", self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> Any:
        tok = self.peek()
        if tok.kind in ("INT", "REAL", "BOOL", "TIME", "STRING"):
            self.pos += 1
            return LiteralExpr(tok.value)
        if self.match("("):
            expr = self.parse_expr()
            self.expect(")")
            return expr
        if tok.kind == "IDENT":
            if self.peek(1).kind == "(":
                name = self.expect("IDENT").value.upper()
                self.expect("(")
                args: list[Any] = []
                if self.peek().kind != ")":
                    args.append(self.parse_expr())
                    while self.match(","):
                        args.append(self.parse_expr())
                self.expect(")")
                return CallExpr(func_name=name, args=args)
            return self.parse_lvalue()
        raise STSyntaxError(
            f"{tok.file}:{tok.line}:{tok.col}: unexpected token in expression: {tok.kind} ({tok.value!r})"
        )


# ---------------------------------------------------------------------------
# Runtime Environment
# ---------------------------------------------------------------------------

class _ExitSignal(Exception):
    pass


class STArray:
    """Fixed-bounds IEC 61131-3 array."""

    def __init__(self, lo: int, hi: int, elem_type: TypeSpec, values: list[Any]) -> None:
        self.lo = lo
        self.hi = hi
        self.elem_type = elem_type
        self.data = list(values)

    def _idx(self, index: int) -> int:
        i = int(index)
        if i < self.lo or i > self.hi:
            raise STRuntimeError(f"Array index {i} out of bounds [{self.lo}..{self.hi}]")
        return i - self.lo

    def get(self, index: int) -> Any:
        return self.data[self._idx(index)]

    def set(self, index: int, value: Any) -> None:
        self.data[self._idx(index)] = _coerce_value(value, self.elem_type)

    def to_list(self) -> list[Any]:
        return list(self.data)

    def copy(self) -> STArray:
        return STArray(self.lo, self.hi, self.elem_type, self.data)


class FBInstance:
    """Runtime memory for one FUNCTION_BLOCK or PROGRAM instance."""

    def __init__(self, definition: FBDef, program: PLCProgram) -> None:
        self.definition = definition
        self.program = program
        self.vars: dict[str, Any] = {}
        self.types: dict[str, TypeSpec] = {}
        self.constants: set[str] = set()
        self.var_temp_decls: list[VarDecl] = []
        self._init_vars()

    def _init_vars(self) -> None:
        self.vars.clear()
        self.types.clear()
        self.constants.clear()
        self.var_temp_decls.clear()
        for decl in self.definition.vars:
            key = decl.name.lower()
            self.types[key] = decl.type_spec
            if decl.constant:
                self.constants.add(key)
            if decl.section == "VAR_TEMP":
                self.var_temp_decls.append(decl)
            self.vars[key] = self.program._default_or_init(decl, self)


def _coerce_value(val: Any, tspec: TypeSpec) -> Any:
    tname = tspec.name.upper()
    if tname == "BOOL":
        return bool(val)
    if tname in ("INT", "DINT", "TIME"):
        return int(val)
    if tname == "UDINT":
        return int(val) & 0xFFFFFFFF
    if tname == "REAL":
        return float(struct.unpack("<f", struct.pack("<f", float(val)))[0])
    if tname == "LREAL":
        return float(val)
    if tname == "ARRAY":
        if isinstance(val, STArray):
            return val.copy()
        if isinstance(val, (list, tuple)):
            assert tspec.array_lo is not None and tspec.array_hi is not None and tspec.elem_type is not None
            expected = tspec.array_hi - tspec.array_lo + 1
            if len(val) != expected:
                raise STRuntimeError(f"Array length mismatch: expected {expected}, got {len(val)}")
            return STArray(tspec.array_lo, tspec.array_hi, tspec.elem_type, [_coerce_value(x, tspec.elem_type) for x in val])
    return val


class GlobalsProxy:
    """Case-insensitive mapping exposing GVL_IO variables to Python callers."""

    def __init__(self, program: PLCProgram) -> None:
        self._prog = program

    def __getitem__(self, name: str) -> Any:
        val = self._prog.get_global(name)
        return val.to_list() if isinstance(val, STArray) else val

    def __setitem__(self, name: str, value: Any) -> None:
        self._prog.set_global(name, value)

    def keys(self) -> list[str]:
        return list(self._prog._global_canonical.values())

    def to_dict(self) -> dict[str, Any]:
        return {canon: self[canon] for canon in self.keys()}


class PLCProgram:
    """Executable PLC program loaded from real ``.st`` files."""

    MAX_WHILE_ITERS = 100_000

    def __init__(
        self,
        global_decls: list[VarDecl],
        pou_defs: dict[str, FBDef],
        entry_program: str = "MAIN",
    ) -> None:
        self._global_decls = global_decls
        self._pou_defs = {k.lower(): v for k, v in pou_defs.items()}
        self._entry_key = entry_program.lower()
        if self._entry_key not in self._pou_defs:
            raise STSyntaxError(f"Entry PROGRAM {entry_program!r} not found")
        self._globals: dict[str, Any] = {}
        self._global_types: dict[str, TypeSpec] = {}
        self._global_constants: set[str] = set()
        self._global_canonical: dict[str, str] = {}
        self._main_inst: FBInstance | None = None
        self.globals = GlobalsProxy(self)
        self.reset()

    @classmethod
    def from_sources(cls, sources: dict[str, str], entry_program: str = "MAIN") -> PLCProgram:
        """Parse and build a ``PLCProgram`` from ``{filename: st_code}``."""
        global_decls: list[VarDecl] = []
        pou_defs: dict[str, FBDef] = {}
        for fname in sorted(sources):
            tokens = tokenize(sources[fname], filename=fname)
            g_decls, pous = Parser(tokens).parse_file()
            global_decls.extend(g_decls)
            for pou in pous:
                key = pou.name.lower()
                if key in pou_defs:
                    raise STSyntaxError(f"Duplicate POU definition {pou.name!r} in {fname}")
                pou_defs[key] = pou
        return cls(global_decls, pou_defs, entry_program=entry_program)

    @classmethod
    def from_directory(cls, directory: Path, entry_program: str = "MAIN") -> PLCProgram:
        """Load all ``.st`` files from ``directory``."""
        st_files = sorted(Path(directory).glob("*.st"))
        if not st_files:
            raise STSyntaxError(f"No .st files found in {directory}")
        sources = {p.name: p.read_text(encoding="utf-8") for p in st_files}
        return cls.from_sources(sources, entry_program=entry_program)

    def reset(self) -> None:
        """Cold-reset all global variables and POU instances to declared initializers."""
        self._globals.clear()
        self._global_types.clear()
        self._global_constants.clear()
        self._global_canonical.clear()
        for decl in self._global_decls:
            key = decl.name.lower()
            self._global_types[key] = decl.type_spec
            self._global_canonical[key] = decl.name
            if decl.constant:
                self._global_constants.add(key)
            self._globals[key] = self._default_or_init(decl, None)
        self._main_inst = FBInstance(self._pou_defs[self._entry_key], self)

    def _default_or_init(self, decl: VarDecl, scope: FBInstance | None) -> Any:
        tspec = decl.type_spec
        tname = tspec.name.upper()
        if tname == "ARRAY":
            assert tspec.array_lo is not None and tspec.array_hi is not None and tspec.elem_type is not None
            count = tspec.array_hi - tspec.array_lo + 1
            if decl.init_expr is not None:
                if isinstance(decl.init_expr, ArrayLiteralExpr):
                    if len(decl.init_expr.elements) != count:
                        raise STSyntaxError(
                            f"Array {decl.name} initializer length {len(decl.init_expr.elements)} != {count}"
                        )
                    vals = [
                        _coerce_value(self._eval_expr(el, scope), tspec.elem_type)
                        for el in decl.init_expr.elements
                    ]
                    return STArray(tspec.array_lo, tspec.array_hi, tspec.elem_type, vals)
                raise STSyntaxError(f"Unsupported array initializer for {decl.name}")
            default_elem = self._default_scalar(tspec.elem_type)
            return STArray(tspec.array_lo, tspec.array_hi, tspec.elem_type, [default_elem] * count)

        fb_key = tname.lower()
        if fb_key in self._pou_defs and self._pou_defs[fb_key].kind == "FUNCTION_BLOCK":
            return FBInstance(self._pou_defs[fb_key], self)

        if decl.init_expr is not None:
            return _coerce_value(self._eval_expr(decl.init_expr, scope), tspec)
        return self._default_scalar(tspec)

    @staticmethod
    def _default_scalar(tspec: TypeSpec) -> Any:
        tname = tspec.name.upper()
        if tname == "BOOL":
            return False
        if tname in ("INT", "DINT", "UDINT", "TIME"):
            return 0
        if tname in ("REAL", "LREAL"):
            return 0.0
        raise STSyntaxError(f"Unsupported type {tspec.name!r}")

    def get_global(self, name: str) -> Any:
        key = name.lower()
        if key not in self._globals:
            raise STRuntimeError(f"Unknown global variable {name!r}")
        return self._globals[key]

    def set_global(self, name: str, value: Any) -> None:
        key = name.lower()
        if key not in self._globals:
            raise STRuntimeError(f"Unknown global variable {name!r}")
        if key in self._global_constants:
            raise STRuntimeError(f"Cannot write CONSTANT global {name!r}")
        self._globals[key] = _coerce_value(value, self._global_types[key])

    def scan(self) -> None:
        """Execute one cyclic scan of the entry PROGRAM."""
        assert self._main_inst is not None
        self._exec_pou(self._main_inst)

    def _exec_pou(self, inst: FBInstance) -> None:
        for decl in inst.var_temp_decls:
            inst.vars[decl.name.lower()] = self._default_or_init(decl, inst)
        try:
            self._exec_stmts(inst.definition.body, inst)
        except _ExitSignal as exc:
            raise STRuntimeError("EXIT used outside loop") from exc

    def _exec_stmts(self, stmts: list[Any], scope: FBInstance) -> None:
        for stmt in stmts:
            if isinstance(stmt, AssignStmt):
                val = self._eval_expr(stmt.expr, scope)
                self._write_lvalue(stmt.target, val, scope)
            elif isinstance(stmt, FBCallStmt):
                fb_obj = self._read_lvalue(stmt.instance, scope)
                if not isinstance(fb_obj, FBInstance):
                    raise STRuntimeError(f"Line {stmt.line}: target is not an FB instance")
                for pin, expr in stmt.in_bindings:
                    pkey = pin.lower()
                    if pkey not in fb_obj.vars:
                        raise STRuntimeError(f"Line {stmt.line}: unknown FB input {pin!r}")
                    fb_obj.vars[pkey] = _coerce_value(self._eval_expr(expr, scope), fb_obj.types[pkey])
                self._exec_pou(fb_obj)
                for pin, target_lval in stmt.out_bindings:
                    pkey = pin.lower()
                    if pkey not in fb_obj.vars:
                        raise STRuntimeError(f"Line {stmt.line}: unknown FB output {pin!r}")
                    self._write_lvalue(target_lval, fb_obj.vars[pkey], scope)
            elif isinstance(stmt, IfStmt):
                taken = False
                for cond, body in stmt.branches:
                    if bool(self._eval_expr(cond, scope)):
                        self._exec_stmts(body, scope)
                        taken = True
                        break
                if not taken:
                    self._exec_stmts(stmt.else_body, scope)
            elif isinstance(stmt, CaseStmt):
                sel = int(self._eval_expr(stmt.selector, scope))
                matched = False
                for arm in stmt.arms:
                    for lo_e, hi_e in arm.labels:
                        lo_v = int(self._eval_expr(lo_e, scope))
                        if hi_e is None:
                            if sel == lo_v:
                                matched = True
                                break
                        else:
                            hi_v = int(self._eval_expr(hi_e, scope))
                            if lo_v <= sel <= hi_v:
                                matched = True
                                break
                    if matched:
                        self._exec_stmts(arm.body, scope)
                        break
                if not matched:
                    self._exec_stmts(stmt.else_body, scope)
            elif isinstance(stmt, ForStmt):
                vkey = stmt.var_name.lower()
                start_v = int(self._eval_expr(stmt.start_expr, scope))
                end_v = int(self._eval_expr(stmt.end_expr, scope))
                step_v = 1 if stmt.by_expr is None else int(self._eval_expr(stmt.by_expr, scope))
                if step_v == 0:
                    raise STRuntimeError("FOR loop BY step cannot be 0")
                cur = start_v
                try:
                    while (cur <= end_v) if step_v > 0 else (cur >= end_v):
                        self._write_simple(vkey, cur, scope)
                        self._exec_stmts(stmt.body, scope)
                        cur += step_v
                except _ExitSignal:
                    pass
            elif isinstance(stmt, WhileStmt):
                iters = 0
                try:
                    while bool(self._eval_expr(stmt.cond, scope)):
                        iters += 1
                        if iters > self.MAX_WHILE_ITERS:
                            raise STRuntimeError(f"Line {stmt.line}: WHILE loop exceeded {self.MAX_WHILE_ITERS} iterations")
                        self._exec_stmts(stmt.body, scope)
                except _ExitSignal:
                    pass
            elif isinstance(stmt, ExitStmt):
                raise _ExitSignal()
            else:
                raise STRuntimeError(f"Unsupported statement node: {type(stmt).__name__}")

    def _resolve_root(self, name: str, scope: FBInstance | None) -> tuple[dict[str, Any], dict[str, TypeSpec], set[str], str]:
        key = name.lower()
        if scope is not None and key in scope.vars:
            return scope.vars, scope.types, scope.constants, key
        if key in self._globals:
            return self._globals, self._global_types, self._global_constants, key
        raise STRuntimeError(f"Undeclared identifier {name!r}")

    def _write_simple(self, key: str, value: Any, scope: FBInstance) -> None:
        if key in scope.vars:
            if key in scope.constants:
                raise STRuntimeError(f"Cannot assign CONSTANT {key!r}")
            scope.vars[key] = _coerce_value(value, scope.types[key])
            return
        if key in self._globals:
            if key in self._global_constants:
                raise STRuntimeError(f"Cannot assign CONSTANT global {key!r}")
            self._globals[key] = _coerce_value(value, self._global_types[key])
            return
        raise STRuntimeError(f"Undeclared variable {key!r}")

    def _read_lvalue(self, lval: LValue, scope: FBInstance | None) -> Any:
        name, idx_expr = lval.parts[0]
        container, _, _, key = self._resolve_root(name, scope)
        cur = container[key]
        if idx_expr is not None:
            if not isinstance(cur, STArray):
                raise STRuntimeError(f"{name!r} is not an array")
            cur = cur.get(int(self._eval_expr(idx_expr, scope)))
        for attr_name, sub_idx in lval.parts[1:]:
            if not isinstance(cur, FBInstance):
                raise STRuntimeError(f"Cannot access member {attr_name!r} on {type(cur).__name__}")
            akey = attr_name.lower()
            if akey not in cur.vars:
                raise STRuntimeError(f"Unknown member {attr_name!r} on {cur.definition.name}")
            cur = cur.vars[akey]
            if sub_idx is not None:
                if not isinstance(cur, STArray):
                    raise STRuntimeError(f"{attr_name!r} is not an array")
                cur = cur.get(int(self._eval_expr(sub_idx, scope)))
        return cur

    def _write_lvalue(self, lval: LValue, value: Any, scope: FBInstance) -> None:
        if len(lval.parts) == 1:
            name, idx_expr = lval.parts[0]
            container, types, consts, key = self._resolve_root(name, scope)
            if key in consts:
                raise STRuntimeError(f"Cannot assign CONSTANT {name!r}")
            if idx_expr is None:
                container[key] = _coerce_value(value, types[key])
            else:
                arr = container[key]
                if not isinstance(arr, STArray):
                    raise STRuntimeError(f"{name!r} is not an array")
                arr.set(int(self._eval_expr(idx_expr, scope)), value)
            return

        # Walk to final FBInstance
        cur: Any = self._read_lvalue(LValue(parts=lval.parts[:-1]), scope)
        if not isinstance(cur, FBInstance):
            raise STRuntimeError("Cannot assign member on non-FB value")
        attr_name, sub_idx = lval.parts[-1]
        akey = attr_name.lower()
        if akey not in cur.vars:
            raise STRuntimeError(f"Unknown member {attr_name!r} on {cur.definition.name}")
        if akey in cur.constants:
            raise STRuntimeError(f"Cannot assign CONSTANT member {attr_name!r}")
        if sub_idx is None:
            cur.vars[akey] = _coerce_value(value, cur.types[akey])
        else:
            arr = cur.vars[akey]
            if not isinstance(arr, STArray):
                raise STRuntimeError(f"{attr_name!r} is not an array")
            arr.set(int(self._eval_expr(sub_idx, scope)), value)

    def _eval_expr(self, expr: Any, scope: FBInstance | None) -> Any:
        if isinstance(expr, LiteralExpr):
            return expr.value
        if isinstance(expr, LValue):
            return self._read_lvalue(expr, scope)
        if isinstance(expr, UnaryExpr):
            val = self._eval_expr(expr.operand, scope)
            if expr.op == "NOT":
                return not bool(val)
            if expr.op == "-":
                return -val
            if expr.op == "+":
                return +val
            raise STRuntimeError(f"Unsupported unary op {expr.op!r}")
        if isinstance(expr, BinaryExpr):
            op = expr.op
            if op == "AND":
                return bool(self._eval_expr(expr.left, scope)) and bool(self._eval_expr(expr.right, scope))
            if op == "OR":
                return bool(self._eval_expr(expr.left, scope)) or bool(self._eval_expr(expr.right, scope))
            if op == "XOR":
                return bool(self._eval_expr(expr.left, scope)) ^ bool(self._eval_expr(expr.right, scope))
            left = self._eval_expr(expr.left, scope)
            right = self._eval_expr(expr.right, scope)
            if op == "+":
                return left + right
            if op == "-":
                return left - right
            if op == "*":
                return left * right
            if op == "/":
                if right == 0:
                    raise STRuntimeError("Division by zero")
                return left / right
            if op == "MOD":
                if right == 0:
                    raise STRuntimeError("Modulo by zero")
                return left % right
            # IEEE-754 comparisons: NaN returns False for =, <, <=, >, >= and True for <>
            if isinstance(left, float) or isinstance(right, float):
                lf, rf = float(left), float(right)
                if math.isnan(lf) or math.isnan(rf):
                    return op == "<>"
                if op == "=":
                    return lf == rf
                if op == "<>":
                    return lf != rf
                if op == "<":
                    return lf < rf
                if op == "<=":
                    return lf <= rf
                if op == ">":
                    return lf > rf
                if op == ">=":
                    return lf >= rf
            if op == "=":
                return left == right
            if op == "<>":
                return left != right
            if op == "<":
                return left < right
            if op == "<=":
                return left <= right
            if op == ">":
                return left > right
            if op == ">=":
                return left >= right
            raise STRuntimeError(f"Unsupported binary op {op!r}")
        if isinstance(expr, CallExpr):
            args = [self._eval_expr(a, scope) for a in expr.args]
            fn = expr.func_name
            if fn == "ABS" and len(args) == 1:
                return abs(args[0])
            if fn == "MIN" and len(args) == 2:
                a, b = args
                if isinstance(a, float) and math.isnan(a):
                    return a
                if isinstance(b, float) and math.isnan(b):
                    return b
                return a if a <= b else b
            if fn == "MAX" and len(args) == 2:
                a, b = args
                if isinstance(a, float) and math.isnan(a):
                    return a
                if isinstance(b, float) and math.isnan(b):
                    return b
                return a if a >= b else b
            if fn == "LIMIT" and len(args) == 3:
                mn, val, mx = args
                return max(mn, min(val, mx))
            if fn == "SEL" and len(args) == 3:
                g, in0, in1 = args
                return in1 if bool(g) else in0
            raise STRuntimeError(f"Unsupported built-in function {fn!r} with {len(args)} args")
        raise STRuntimeError(f"Unsupported expression node: {type(expr).__name__}")
