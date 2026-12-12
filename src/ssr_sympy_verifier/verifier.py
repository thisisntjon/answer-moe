"""Sandboxed, AST-restricted SymPy mathematical assertion verifier (zero arbitrary code execution).

Standalone MIT-licensed library with zero private data store coupling.
"""

from __future__ import annotations

import ast
import math
from dataclasses import asdict, dataclass
from typing import Any

import sympy as sp

MAX_EXPR_CHARS = 400
MAX_AST_NODES = 128
MAX_EXPONENT = 200.0
MAX_FACTORIAL_ARG = 200
MAX_STIRLING_N = 100
MAX_BINOMIAL_ABS = 500


def _bounded_int(val: sp.Expr, name: str) -> int:
    if not val.is_integer:
        raise ValueError(f"{name} requires an integer argument")
    return int(val)


def _safe_factorial(n: sp.Expr) -> sp.Expr:
    ni = _bounded_int(n, "factorial")
    if ni < 0 or ni > MAX_FACTORIAL_ARG:
        raise ValueError(f"factorial argument must be in [0, {MAX_FACTORIAL_ARG}]")
    return sp.factorial(ni)


def _safe_stirling(n: sp.Expr, k: sp.Expr, kind: int) -> sp.Expr:
    ni = _bounded_int(n, f"stirling{kind}")
    ki = _bounded_int(k, f"stirling{kind}")
    if ni < 0 or ni > MAX_STIRLING_N or ki < 0 or ki > ni:
        raise ValueError(f"stirling{kind} requires 0 <= k <= n <= {MAX_STIRLING_N}")
    return sp.functions.combinatorial.numbers.stirling(ni, ki, kind=kind)


def _safe_binomial(n: sp.Expr, k: sp.Expr) -> sp.Expr:
    ni = _bounded_int(n, "binomial")
    ki = _bounded_int(k, "binomial")
    if abs(ni) > MAX_BINOMIAL_ABS or abs(ki) > MAX_BINOMIAL_ABS:
        raise ValueError(f"binomial arguments must satisfy |n|, |k| <= {MAX_BINOMIAL_ABS}")
    return sp.binomial(ni, ki)


def _safe_rational(p: sp.Expr, q: sp.Expr = sp.Integer(1)) -> sp.Expr:
    pi_val = _bounded_int(p, "Rational")
    qi_val = _bounded_int(q, "Rational")
    if qi_val == 0:
        raise ValueError("Rational denominator cannot be zero")
    return sp.Rational(pi_val, qi_val)


SAFE_FUNCS: dict[str, Any] = {
    "abs": sp.Abs,
    "sqrt": sp.sqrt,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "factorial": _safe_factorial,
    "binomial": _safe_binomial,
    "stirling2": lambda n, k: _safe_stirling(n, k, kind=2),
    "stirling1": lambda n, k: _safe_stirling(n, k, kind=1),
    "Rational": _safe_rational,
    "pi": sp.pi,
    "E": sp.E,
}

ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.USub,
    ast.UAdd,
)


def _validate_ast(expr: str) -> ast.Expression:
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Math expression must be a non-empty string")
    if len(expr) > MAX_EXPR_CHARS:
        raise ValueError(f"Expression exceeds {MAX_EXPR_CHARS}-character safety limit")
    if "__" in expr:
        raise ValueError("Dunder tokens are forbidden in math expressions")
    tree = ast.parse(expr, mode="eval")
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise ValueError(f"AST exceeds {MAX_AST_NODES}-node complexity limit")
        if not isinstance(node, ALLOWED_AST_NODES):
            raise ValueError(f"Disallowed AST node in math verifier: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id not in SAFE_FUNCS:
            raise ValueError(f"Disallowed identifier in math verifier: {node.id!r}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCS:
                raise ValueError("Only allowlisted pure math functions may be called")
            if node.keywords:
                raise ValueError("Keyword arguments disallowed in math verifier")
        if isinstance(node, ast.Constant):
            # In Python bool is a subclass of int; explicitly reject booleans too.
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Non-numeric constant disallowed: {type(node.value).__name__}")
    return tree


def _eval_node(node: ast.AST) -> sp.Expr:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, int):
            return sp.Integer(node.value)
        return sp.Float(node.value)
    if isinstance(node, ast.Name):
        val = SAFE_FUNCS[node.id]
        if callable(val):
            raise ValueError(f"Function {node.id!r} used as bare value")
        return val
    if isinstance(node, ast.UnaryOp):
        v = _eval_node(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return sp.floor(left / right)
        if isinstance(node.op, ast.Mod):
            return sp.Mod(left, right)
        if isinstance(node.op, ast.Pow):
            if right.is_number and abs(float(right.evalf())) > MAX_EXPONENT:
                raise ValueError(f"Exponent magnitude > {int(MAX_EXPONENT)} disallowed")
            return left**right
    if isinstance(node, ast.Call):
        fn = SAFE_FUNCS[node.func.id]
        if not callable(fn):
            raise ValueError(f"Constant {node.func.id!r} is not callable")
        args = [_eval_node(a) for a in node.args]
        return sp.sympify(fn(*args))
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def evaluate_safe_expr(expr: str) -> sp.Expr:
    """Parse and evaluate a pure math expression strictly inside the AST sandbox."""
    return _eval_node(_validate_ast(expr))


@dataclass
class MathCheckResult:
    lhs: str
    rhs: str
    passed: bool
    lhs_value: str | None = None
    rhs_value: str | None = None
    abs_diff: float | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_math_assertion(
    lhs: str,
    rhs: str,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> MathCheckResult:
    """Verify lhs == rhs symbolically or numerically within tolerance under strict AST sandbox."""
    try:
        l_expr = evaluate_safe_expr(lhs)
        r_expr = evaluate_safe_expr(rhs)
        diff_sym = sp.simplify(l_expr - r_expr)
        if diff_sym == 0:
            return MathCheckResult(
                lhs=lhs,
                rhs=rhs,
                passed=True,
                lhs_value=str(l_expr),
                rhs_value=str(r_expr),
                abs_diff=0.0,
            )
        l_num = float(l_expr.evalf(30))
        r_num = float(r_expr.evalf(30))
        adiff = abs(l_num - r_num)
        ok = math.isclose(l_num, r_num, rel_tol=rel_tol, abs_tol=abs_tol)
        return MathCheckResult(
            lhs=lhs,
            rhs=rhs,
            passed=ok,
            lhs_value=f"{l_num:.12g}",
            rhs_value=f"{r_num:.12g}",
            abs_diff=adiff,
        )
    except Exception as exc:
        return MathCheckResult(lhs=lhs, rhs=rhs, passed=False, error=str(exc))
