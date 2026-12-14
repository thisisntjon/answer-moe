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
MAX_EXP_ARG = 700.0
MAX_INT_BITS = 4096
MAX_FACTORIAL_ARG = 200
MAX_STIRLING_N = 100
MAX_BINOMIAL_ABS = 500


def _check_magnitude(val: sp.Expr) -> sp.Expr:
    if val in (sp.oo, -sp.oo, sp.zoo, sp.nan) or val.is_finite is False:
        raise ValueError("Non-finite expression disallowed in math verifier")
    if isinstance(val, sp.Integer):
        if abs(int(val)).bit_length() > MAX_INT_BITS:
            raise ValueError(f"Integer magnitude exceeds {MAX_INT_BITS}-bit safety limit")
    elif isinstance(val, sp.Rational):
        if abs(int(val.p)).bit_length() > MAX_INT_BITS or abs(int(val.q)).bit_length() > MAX_INT_BITS:
            raise ValueError(f"Rational magnitude exceeds {MAX_INT_BITS}-bit safety limit")
    return val


def _safe_exp(x: sp.Expr) -> sp.Expr:
    if not x.is_number:
        raise ValueError("exp requires a numeric argument")
    re_val = float(sp.re(x).evalf())
    if not math.isfinite(re_val) or abs(re_val) > MAX_EXP_ARG:
        raise ValueError(f"exp argument magnitude > {int(MAX_EXP_ARG)} disallowed")
    return _check_magnitude(sp.exp(x))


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
    "exp": _safe_exp,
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
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError("Non-finite float constant disallowed")
            if isinstance(node.value, int) and abs(node.value).bit_length() > MAX_INT_BITS:
                raise ValueError(f"Integer constant exceeds {MAX_INT_BITS}-bit safety limit")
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
            return _check_magnitude(left + right)
        if isinstance(node.op, ast.Sub):
            return _check_magnitude(left - right)
        if isinstance(node.op, ast.Mult):
            return _check_magnitude(left * right)
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ValueError("Division by zero disallowed")
            return _check_magnitude(left / right)
        if isinstance(node.op, ast.FloorDiv):
            if right == 0:
                raise ValueError("Floor division by zero disallowed")
            return _check_magnitude(sp.floor(left / right))
        if isinstance(node.op, ast.Mod):
            if right == 0:
                raise ValueError("Modulo by zero disallowed")
            return _check_magnitude(sp.Mod(left, right))
        if isinstance(node.op, ast.Pow):
            if not right.is_number:
                raise ValueError("Non-numeric exponent disallowed")
            try:
                exp_val = float(right.evalf())
            except TypeError as exc:
                raise ValueError("Complex exponent disallowed") from exc
            if not math.isfinite(exp_val) or abs(exp_val) > MAX_EXPONENT:
                raise ValueError(f"Exponent magnitude > {int(MAX_EXPONENT)} disallowed")
            if isinstance(left, sp.Integer):
                base_int = abs(int(left))
                if base_int > 1 and abs(exp_val) * max(base_int.bit_length() - 1, 1) > MAX_INT_BITS:
                    raise ValueError(f"Power result exceeds {MAX_INT_BITS}-bit safety limit")
            elif isinstance(left, sp.Rational):
                max_bits = max(abs(int(left.p)).bit_length(), abs(int(left.q)).bit_length(), 1)
                if abs(exp_val) * max_bits > MAX_INT_BITS:
                    raise ValueError(f"Power result exceeds {MAX_INT_BITS}-bit safety limit")
            elif left.is_number:
                base_abs = abs(complex(left.evalf()))
                if not math.isfinite(base_abs):
                    raise ValueError("Non-finite power base disallowed")
                if base_abs > 1.0 and abs(exp_val) * math.log2(base_abs) > MAX_INT_BITS:
                    raise ValueError(f"Power result exceeds {MAX_INT_BITS}-bit safety limit")
            return _check_magnitude(left**right)
    if isinstance(node, ast.Call):
        fn = SAFE_FUNCS[node.func.id]
        if not callable(fn):
            raise ValueError(f"Constant {node.func.id!r} is not callable")
        args = [_eval_node(a) for a in node.args]
        return _check_magnitude(sp.sympify(fn(*args)))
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
        if not (math.isfinite(rel_tol) and rel_tol >= 0.0 and math.isfinite(abs_tol) and abs_tol >= 0.0):
            raise ValueError("Tolerances must be finite and non-negative")
        l_expr = _check_magnitude(evaluate_safe_expr(lhs))
        r_expr = _check_magnitude(evaluate_safe_expr(rhs))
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
        if not (math.isfinite(l_num) and math.isfinite(r_num)):
            return MathCheckResult(
                lhs=lhs,
                rhs=rhs,
                passed=False,
                error="Non-finite numeric evaluation disallowed (overflow/inf/nan)",
            )
        adiff = abs(l_num - r_num)
        if not math.isfinite(adiff):
            return MathCheckResult(
                lhs=lhs,
                rhs=rhs,
                passed=False,
                error="Non-finite numeric difference disallowed",
            )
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
