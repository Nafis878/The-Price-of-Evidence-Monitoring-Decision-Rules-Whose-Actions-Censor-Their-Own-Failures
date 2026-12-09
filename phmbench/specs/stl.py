"""Signal temporal logic (STL) specifications over one episode, with quantitative robustness.

Syntax (discrete time, one step = one life step)::

    G (rul <= 10 -> O replace)                 # never get within 10 steps of failure un-replaced
    G[0,inf] (rul <= 5 -> O[0,3] alert)        # an alert in the last 3 steps whenever RUL <= 5
    F[0,50] replace or G (x.T30_mean < 1600)

Operators: ``not and or ->``; future ``G`` (always), ``F`` (eventually); past ``O`` (once),
``H`` (historically). Each may take an interval ``[a,b]`` in steps (``b`` may be ``inf``; default
``[0,inf]``). Atoms compare numeric expressions (``rul - 2 < x.foo``). A bare signal name such as
``replace`` means "signal > 0.5".

Robustness ρ(φ, t) is the usual min/max semantics: positive = satisfied, with margin |ρ|. Windows
falling off the end of the trace use the weak reading for G/H (vacuously true) and the strong
reading for F/O (false). A spec holds on an episode iff ρ(φ, 0) > 0.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from phmbench.rules.dsl import Parser, RuleError, evaluate

TEMPORAL = ("G", "F", "O", "H")
_TOK = re.compile(r"\s*(?:(?P<num>\d+\.?\d*(?:[eE][-+]?\d+)?)"
                  r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)?)"
                  r"|(?P<op><=|>=|==|!=|->|[-+*/(),<>\[\]]))")


def _tokens(text):
    out, pos, text = [], 0, text.strip()
    while pos < len(text):
        m = _TOK.match(text, pos)
        if not m or m.end() == pos:
            raise RuleError(f"cannot read {text[pos:pos + 15]!r}")
        out.append((m.lastgroup, m.group(m.lastgroup)))
        pos = m.end()
    return out


class _STLParser(Parser):
    def __init__(self, tokens):
        super().__init__(tokens, allow_names=None)

    def feature(self, name):                       # any signal name is allowed in a spec
        return name

    def formula(self):
        left = self.cond()
        if self.peek()[1] == "->":
            self.take()
            return {"op": "->", "args": [left, self.formula()]}
        return left

    def neg(self):
        v = self.peek()[1]
        if v in TEMPORAL and (self.peek(1)[1] in ("[", "(") or self.peek(1)[0] == "name"):
            self.take()
            a, b = 0, np.inf
            if self.peek()[1] == "[":
                self.take("[")
                a = int(float(self.take()[1]))
                self.take(",")
                hi = self.take()[1]
                b = np.inf if hi == "inf" else int(float(hi))
                self.take("]")
                if b < a:
                    raise RuleError(f"{v}[{a},{b}]: empty interval")
            return {"op": v, "a": a, "b": b, "args": [self.neg()]}
        if v == "not":
            self.take()
            return {"op": "not", "args": [self.neg()]}
        if v == "(" and self._paren_is_condition():
            self.take("(")
            node = self.formula()
            self.take(")")
            return node
        # bare boolean signal: "replace" means replace > 0.5
        kind, name = self.peek()
        if kind == "name" and self.peek(1)[1] not in ("<", "<=", ">", ">=", "==", "!=", "+", "-", "*", "/", "("):
            self.take()
            return {"op": ">", "args": [{"feature": name}, {"const": 0.5}]}
        return self.atom()

    def _paren_is_condition(self):
        depth, j = 0, self.i
        while j < len(self.toks):
            v = self.toks[j][1]
            if v == "(":
                depth += 1
            elif v == ")":
                depth -= 1
                if depth == 0:
                    nxt = self.toks[j + 1][1] if j + 1 < len(self.toks) else None
                    return nxt not in ("<", "<=", ">", ">=", "==", "!=", "+", "-", "*", "/")
            elif depth == 1 and (v in ("<", "<=", ">", ">=", "==", "!=", "and", "or", "not", "->") or v in TEMPORAL):
                return True
            j += 1
        return False


def _signals_of(node) -> set[str]:
    out = {node["feature"]} if "feature" in node else set()
    for a in node.get("args", []):
        out |= _signals_of(a)
    return out


def _window_reduce(r: np.ndarray, a: int, b: float, future: bool, use_min: bool) -> np.ndarray:
    n = len(r)
    empty = np.inf if use_min else -np.inf
    acc = np.minimum.accumulate if use_min else np.maximum.accumulate
    if np.isinf(b):                                   # unbounded: one cumulative pass, O(n)
        out = np.full(n, empty)
        if future:                                    # reduce r[t+a:]
            suffix = acc(r[::-1])[::-1]
            out[: max(0, n - a)] = suffix[a:]
        else:                                         # reduce r[:t-a+1]
            prefix = acc(r)
            out[a:] = prefix[: n - a] if a < n else out[a:]
        return out
    out = np.empty(n)
    red = np.min if use_min else np.max
    for t in range(n):
        if future:
            lo, hi = t + a, (n - 1 if np.isinf(b) else min(n - 1, t + int(b)))
        else:
            lo, hi = (0 if np.isinf(b) else max(0, t - int(b))), t - a
        out[t] = red(r[lo:hi + 1]) if lo <= hi and lo < n and hi >= 0 else empty
    return out


def robustness(node: dict, sig: dict) -> np.ndarray:
    op = node.get("op")
    if op in ("<", "<=", ">", ">="):
        l, r = evaluate(node["args"][0], sig), evaluate(node["args"][1], sig)
        return (r - l) if op in ("<", "<=") else (l - r)
    if op in ("==", "!="):
        l, r = evaluate(node["args"][0], sig), evaluate(node["args"][1], sig)
        eq = np.where(l == r, 1.0, -1.0)
        return eq if op == "==" else -eq
    if op == "not":
        return -robustness(node["args"][0], sig)
    if op == "and":
        return np.minimum(robustness(node["args"][0], sig), robustness(node["args"][1], sig))
    if op == "or":
        return np.maximum(robustness(node["args"][0], sig), robustness(node["args"][1], sig))
    if op == "->":
        return np.maximum(-robustness(node["args"][0], sig), robustness(node["args"][1], sig))
    if op in TEMPORAL:
        r = robustness(node["args"][0], sig)
        return _window_reduce(r, node["a"], node["b"], future=op in ("G", "F"), use_min=op in ("G", "H"))
    raise RuleError(f"not a formula: {node}")


def _frame(signals) -> pd.DataFrame:
    if isinstance(signals, pd.DataFrame):
        return signals.reset_index(drop=True)
    return pd.DataFrame({k: np.asarray(v, dtype=float) for k, v in signals.items()})


@dataclass(frozen=True)
class Spec:
    text: str
    ast: dict

    @staticmethod
    def parse(text: str) -> "Spec":
        p = _STLParser(_tokens(text))
        ast = p.formula()
        if not p.done():
            raise RuleError(f"unexpected {p.peek()[1]!r} in spec")
        return Spec(text.strip(), ast)

    @property
    def signals(self) -> set[str]:
        return _signals_of(self.ast)

    def robustness(self, signals: dict) -> float:
        """ρ(φ, 0) for one episode, given equal-length signal arrays."""
        frame = _frame(signals)
        missing = self.signals - set(frame.columns)
        if missing:
            raise RuleError(f"signals {sorted(missing)} not available in this episode")
        return float(robustness(self.ast, frame)[0])

    def holds(self, signals: dict) -> bool:
        return self.robustness(signals) > 0

    def __str__(self):
        return self.text


def safety_spec(k: int) -> Spec:
    """The benchmark's core requirement: the asset is replaced with at least k steps of life left."""
    return Spec.parse(f"G (rul <= {k} -> O replace)")
