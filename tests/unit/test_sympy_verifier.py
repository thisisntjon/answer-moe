"""Unit and adversarial security tests for vendored `ssr_sympy_verifier` (.[math] extra)."""

from __future__ import annotations

import json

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
        "(2 ** 200) ** 200",
        "(factorial(200) ** 200) ** 200",
        "exp(701)",
        "exp(1000)",
        "factorial(10000)",
        "stirling2(500, 10)",
        "binomial(10000, 5000)",
        "1 / 0",
        "1 + " * 150 + "1",
    ]
    for payload in dos_payloads:
        res = verify_math_assertion(payload, "1")
        assert not res.passed, f"DoS payload unexpectedly passed: {payload[:40]}"
        assert res.error is not None, f"Expected DoS guard error for: {payload[:40]}"


def test_non_finite_overflow_never_passes_or_emits_nan() -> None:
    from ssr_sympy_verifier import verify_math_assertion

    overflow_pairs = [
        ("exp(1000)", "exp(2000)"),
        ("1e308 * 10", "1e308 * 20"),
        ("10 ** 200 * 10 ** 200", "10 ** 200 * 10 ** 200 * 2"),
    ]
    for lhs, rhs in overflow_pairs:
        res = verify_math_assertion(lhs, rhs)
        assert not res.passed, f"Non-finite pair unexpectedly passed: {lhs} == {rhs}"
        assert res.error is not None
        assert res.abs_diff is None
        # Must serialize cleanly as strict RFC 8259 JSON (no NaN/Infinity tokens).
        json.dumps(res.to_dict(), allow_nan=False)

    # Identical exact symbolic values > float64 max still simplify cleanly with abs_diff == 0.0 and valid JSON.
    exact_large = verify_math_assertion("1e308 * 10", "1e308 * 10")
    assert exact_large.passed and exact_large.abs_diff == 0.0
    json.dumps(exact_large.to_dict(), allow_nan=False)

    neg_tol = verify_math_assertion("1 + 1", "2", rel_tol=-1.0)
    assert not neg_tol.passed and neg_tol.error is not None


def test_sympy_verifier_cli_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    from ssr_sympy_verifier.__main__ import main

    rc_ok = main(["stirling2(10, 4)", "34105"])
    out_ok = json.loads(capsys.readouterr().out)
    assert rc_ok == 0 and out_ok["passed"] is True

    rc_bad = main(["stirling2(10, 4)", "26335"])
    out_bad = json.loads(capsys.readouterr().out)
    assert rc_bad == 1 and out_bad["passed"] is False and out_bad["error"] is None

    rc_inf = main(["exp(1000)", "exp(2000)"])
    out_inf = json.loads(capsys.readouterr().out)
    assert rc_inf == 1 and out_inf["passed"] is False and out_inf["error"] is not None
