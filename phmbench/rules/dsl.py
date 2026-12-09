"""A small, typed language for maintenance decision rules.

Text form (one clause per line; the first clause whose condition holds decides the action)::

    when p.q10 < 15 do replace
    when trend(x.T30_mean, 20) > 0.05 and w.Fc == 3 do inspect
    else continue

* Features: ``x.*`` observations, ``w.*`` operating context, ``p.*`` predictor outputs, ``t`` (age).
  ``h.*`` (hidden ground truth) is rejected, so a rule can never see labels.
* Window functions look only at the past, current step included, so rules are causal by
  construction: ``mean, std, min, max, trend, delta`` with arguments (feature, k steps).
* Arithmetic ``+ - * /``, comparisons ``< <= > >= == !=``, logic ``and or not``, parentheses.
* Actions: ``continue``, ``inspect``, ``replace`` (and ``derate`` for interventional tiers).

A rule's canonical form is a JSON AST; its hash identifies it in certificates.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

ACTIONS = ("continue", "inspect", "replace", "derate")
WINDOW_FUNCS = ("mean", "std", "min", "max", "trend", "delta")
FEATURE_PREFIXES = ("x.", "w.", "p.")
_CMP = ("<=", ">=", "==", "!=", "<", ">")

_TOKEN = re.compile(r"\s*(?:(?P<num>\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?)"
                    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)?)"
                    r"|(?P<op><=|>=|==|!=|->|[-+*/(),<>]))")


class RuleError(ValueError):
    pass


def tokenize(text: str) -> list[tuple[str, str]]:
    out, pos, text = [], 0, text.strip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise RuleError(f"cannot read {text[pos:pos + 15]!r}")
        kind = m.lastgroup
        out.append((kind, m.group(kind)))
        pos = m.end()
    return out


class Parser:
    """Recursive-descent parser for conditions and numeric expressions (shared with STL specs)."""

    def __init__(self, tokens, allow_names=None):
        self.toks, self.i, self.allow = tokens, 0, allow_names

    def peek(self, k=0):
        return self.toks[self.i + k] if self.i + k < len(self.toks) else (None, None)

    def take(self, value=None):
        tok = self.peek()
        if tok[0] is None or (value is not None and tok[1] != value):
            raise RuleError(f"expected {value!r}, found {tok[1]!r}")
        self.i += 1
        return tok

    def done(self):
        return self.i >= len(self.toks)

    # ---- conditions -------------------------------------------------------------------------
    def cond(self):
        node = self.conj()
        while self.peek()[1] == "or":
            self.take()
            node = {"op": "or", "args": [node, self.conj()]}
        return node

    def conj(self):
        node = self.neg()
        while self.peek()[1] == "and":
            self.take()
            node = {"op": "and", "args": [node, self.neg()]}
        return node

    def neg(self):
        if self.peek()[1] == "not":
            self.take()
            return {"op": "not", "args": [self.neg()]}
        if self.peek()[1] == "(" and self._paren_is_condition():
            self.take("(")
            node = self.cond()
            self.take(")")
            return node
        return self.atom()

    def _paren_is_condition(self):
        """Does the parenthesis at the cursor hold a condition (vs a numeric expression)?"""
        depth, j = 0, self.i
        while j < len(self.toks):
            v = self.toks[j][1]
            if v == "(":
                depth += 1
            elif v == ")":
                depth -= 1
                if depth == 0:
                    nxt = self.toks[j + 1][1] if j + 1 < len(self.toks) else None
                    return nxt not in _CMP and nxt not in ("+", "-", "*", "/")
            elif depth == 1 and (v in _CMP or v in ("and", "or", "not")):
                return True
            j += 1
        return False

    def atom(self):
        left = self.expr()
        op = self.peek()[1]
        if op not in _CMP:
            raise RuleError(f"expected a comparison after {left}, found {op!r}")
        self.take()
        return {"op": op, "args": [left, self.expr()]}

    # ---- numeric expressions ---------------------------------------------------------------
    def expr(self):
        node = self.term()
        while self.peek()[1] in ("+", "-"):
            op = self.take()[1]
            node = {"op": op, "args": [node, self.term()]}
        return node

    def term(self):
        node = self.factor()
        while self.peek()[1] in ("*", "/"):
            op = self.take()[1]
            node = {"op": op, "args": [node, self.factor()]}
        return node

    def factor(self):
        kind, v = self.peek()
        if v == "-":
            self.take()
            return {"op": "neg", "args": [self.factor()]}
        if v == "(":
            self.take()
            node = self.expr()
            self.take(")")
            return node
        if kind == "num":
            self.take()
            return {"const": float(v)}
        if kind == "name":
            self.take()
            if v in WINDOW_FUNCS and self.peek()[1] == "(":
                self.take("(")
                feat = self.feature(self.take()[1])
                self.take(",")
                k = self.take()
                if k[0] != "num" or float(k[1]) < 1 or float(k[1]) != int(float(k[1])):
                    raise RuleError(f"{v}(): window must be a positive integer, got {k[1]}")
                self.take(")")
                return {"fn": v, "feature": feat, "k": int(float(k[1]))}
            return {"feature": self.feature(v)}
        raise RuleError(f"unexpected {v!r}")

    def feature(self, name):
        if self.allow is not None:
            if name not in self.allow and not name.startswith(tuple(self.allow)):
                raise RuleError(f"{name!r} is not allowed here")
        elif name != "t" and not name.startswith(FEATURE_PREFIXES):
            raise RuleError(f"{name!r}: rules may only use t, x.*, w.*, p.* (h.* is hidden ground truth)")
        return name


# ---- evaluation ---------------------------------------------------------------------------
def _window(series: pd.Series, fn: str, k: int) -> np.ndarray:
    s = series.astype(float)
    if fn == "delta":
        return (s - s.shift(k)).to_numpy()
    r = s.rolling(k, min_periods=1)
    if fn == "trend":                         # least-squares slope per step over the last k steps
        i = pd.Series(np.arange(len(s), dtype=float), index=s.index)
        mi, ms = i.rolling(k, min_periods=2).mean(), r.mean()
        cov = (i * s).rolling(k, min_periods=2).mean() - mi * ms
        var = (i * i).rolling(k, min_periods=2).mean() - mi * mi
        return (cov / var.replace(0, np.nan)).to_numpy()
    if fn == "std":
        return s.rolling(k, min_periods=2).std(ddof=0).to_numpy()
    return getattr(r, fn)().to_numpy()


def evaluate(node: dict, frame: pd.DataFrame) -> np.ndarray:
    """Value of an expression or condition at every row of ``frame`` (one asset, time-ordered).
    Comparisons involving NaN (e.g. a window not yet filled) are False."""
    if "const" in node:
        return np.full(len(frame), node["const"])
    if "feature" in node and "fn" not in node:
        return frame[node["feature"]].to_numpy(dtype=float)
    if "fn" in node:
        return _window(frame[node["feature"]], node["fn"], node["k"])
    op, args = node["op"], node["args"]
    if op == "and":
        return evaluate(args[0], frame) & evaluate(args[1], frame)
    if op == "or":
        return evaluate(args[0], frame) | evaluate(args[1], frame)
    if op == "not":
        return ~evaluate(args[0], frame)
    if op == "neg":
        return -evaluate(args[0], frame)
    a, b = evaluate(args[0], frame), evaluate(args[1], frame)
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide,
                "<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal,
                "==": np.equal, "!=": np.not_equal}[op](a, b)


def features_used(node) -> set[str]:
    if isinstance(node, dict):
        out = {node["feature"]} if "feature" in node else set()
        for a in node.get("args", []):
            out |= features_used(a)
        return out
    return set()


def size(node) -> int:
    return 1 + sum(size(a) for a in node.get("args", [])) if isinstance(node, dict) else 0


def to_text(node) -> str:
    if "const" in node:
        return f"{node['const']:g}"
    if "fn" in node:
        return f"{node['fn']}({node['feature']}, {node['k']})"
    if "feature" in node:
        return node["feature"]
    op, args = node["op"], node["args"]
    if op == "not":
        return f"not ({to_text(args[0])})"
    if op == "neg":
        return f"-({to_text(args[0])})"
    l, r = to_text(args[0]), to_text(args[1])
    if op in ("and", "or"):
        return f"({l}) {op} ({r})"
    return f"{l} {op} {r}"


# ---- rules --------------------------------------------------------------------------------
@dataclass(frozen=True)
class Rule:
    clauses: tuple                     # ((condition AST, action), ...)
    default: str = "continue"
    name: str = ""

    @staticmethod
    def parse(text: str, name: str = "") -> "Rule":
        clauses, default = [], "continue"
        for raw in text.strip().splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("else"):
                default = _action(line[4:].strip())
                continue
            m = re.fullmatch(r"when\s+(.+?)\s+do\s+(\w+)", line)
            if not m:
                raise RuleError(f"expected 'when <condition> do <action>' or 'else <action>': {line!r}")
            p = Parser(tokenize(m.group(1)))
            cond = p.cond()
            if not p.done():
                raise RuleError(f"unexpected {p.peek()[1]!r} in {line!r}")
            clauses.append((cond, _action(m.group(2))))
        if not clauses:
            raise RuleError("a rule needs at least one 'when ... do ...' clause")
        return Rule(tuple(clauses), default, name)

    def to_json(self) -> dict:
        return {"clauses": [{"when": c, "do": a} for c, a in self.clauses], "else": self.default}

    @staticmethod
    def from_json(d: dict, name: str = "") -> "Rule":
        return Rule(tuple((c["when"], _action(c["do"])) for c in d["clauses"]), _action(d["else"]), name)

    @property
    def hash(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()[:12]

    @property
    def text(self) -> str:
        return "\n".join([f"when {to_text(c)} do {a}" for c, a in self.clauses] + [f"else {self.default}"])

    @property
    def size(self) -> int:
        return sum(size(c) for c, _ in self.clauses)

    @property
    def features(self) -> set[str]:
        return set().union(*(features_used(c) for c, _ in self.clauses))

    def actions(self, frame: pd.DataFrame) -> np.ndarray:
        """Action chosen at every row of one asset's time-ordered feature frame."""
        out = np.full(len(frame), self.default, dtype=object)
        decided = np.zeros(len(frame), dtype=bool)
        for cond, action in self.clauses:
            hit = evaluate(cond, frame).astype(bool) & ~decided
            out[hit] = action
            decided |= hit
        return out

    def __str__(self):
        return self.text


def _action(a: str) -> str:
    if a not in ACTIONS:
        raise RuleError(f"unknown action {a!r}; choose from {ACTIONS}")
    return a
