"""Unit and adversarial security tests for vendored `ssr_sympy_verifier` (.[math] extra)."""

from __future__ import annotations

import pytest

try:
    import sympy  # noqa: F401

    HAS_SYMPY = True
except ImportError:
    HAS_SYMPY = False

pytestmark = pytest.mark.skipif(not HAS_SYMPY, reason="Optional [math] extra (sympy) not installed")


def test_exact_symbolic_and_benchmark_proofs() -> None:
    from ssr_sympy_verifier import verify_math_assertion

    r1 = verify_math_assertion("stirling2(10, 4)", "34105")
    assert r1.passed and r1.abs_diff == 0.0

    r1_gold = verify_math_assertion("stirling2(10, 4)", "26335")
    assert not r1_gold.passed and r1_gold.error is None

    r2 = verify_math_assertion("acos((-1 + sqrt(801))/40) * 180 / pi", "46.9568790990")
    assert r2.passed

    r3 = verify_math_assertion("Rational(1, 3) + Rational(1, 6)", "Rational(1, 2)")
    assert r3.passed and r3.abs_diff == 0.0

    r4 = verify_math_assertion("sin(pi / 6)", "Rational(1, 2)")
    assert r4.passed

    r5 = verify_math_assertion("binomial(10, 3)", "120")
    assert r5.passed


def test_adversarial_code_injection_blocked() -> None:
    from ssr_sympy_verifier import verify_math_assertion

    attacks = [
        "__import__('os').system('echo pwned')",
        "().__class__.__base__.__subclasses__()",
        "pi.evalf()",
        "[x for x in range(10)]",
        "(lambda x: x)(1)",
        "open('/etc/passwd')",
        "abs(x=1)",
        "'hello'",
        "True + 1",
        "pi(1)",
        "sqrt",
    ]
    for payload in attacks:
        res = verify_math_assertion(payload, "1")
        assert not res.passed, f"Attack unexpectedly passed: {payload}"
        assert res.error is not None, f"Expected sandbox rejection error for: {payload}"


def test_resource_dos_bounds_enforced() -> None:
    from ssr_sympy_verifier import verify_math_assertion

    dos_payloads = [
        "2 ** 10000",
        "factorial(10000)",
        "stirling2(500, 10)",
        "binomial(10000, 5000)",
        "1 + " * 150 + "1",
    ]
    for payload in dos_payloads:
        res = verify_math_assertion(payload, "1")
        assert not res.passed, f"DoS payload unexpectedly passed: {payload[:40]}"
        assert res.error is not None, f"Expected DoS guard error for: {payload[:40]}"
