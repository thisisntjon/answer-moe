"""Chamber 3a deterministic CPU symbolic/numeric verification via optional `ssr_sympy_verifier` (M5).

Lazy-imports `ssr_sympy_verifier` (which depends on optional `.[math]` extra `sympy`) so base
installs without `[math]` experience zero import regressions. Explicit `math_assertions`
fail closed (`UNAVAILABLE` -> `ABSTAIN`) when `sympy` is missing, short-circuit to `QUARANTINE`
at zero GPU cost on contradiction, and NEVER bypass Chamber 3b primary-source entailment on pass.
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Literal, Sequence


@dataclass(frozen=True)
class MathGateOutcome:
    """Result of running Chamber 3a over a candidate's explicit `(lhs, rhs)` math assertions."""

    status: Literal["SKIPPED", "PASSED", "FAILED", "UNAVAILABLE"]
    reason: str
    checks: tuple[dict[str, Any], ...] = ()


def is_sympy_available() -> bool:
    """Return True iff `sympy` and `ssr_sympy_verifier` are importable in this environment."""
    try:
        return (
            importlib.util.find_spec("sympy") is not None
            and importlib.util.find_spec("ssr_sympy_verifier") is not None
        )
    except (ImportError, ValueError):
        return False


def verify_candidate_math_assertions(
    assertions: Sequence[tuple[str, str]],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-9,
) -> MathGateOutcome:
    """Verify explicit `(lhs, rhs)` symbolic/numeric pairs deterministically on CPU."""
    if not assertions:
        return MathGateOutcome(status="SKIPPED", reason="No explicit math assertions attached.")

    if not is_sympy_available():
        return MathGateOutcome(
            status="UNAVAILABLE",
            reason="Optional [math] extra (sympy) not installed to verify explicit math_assertions.",
        )

    try:
        from ssr_sympy_verifier import verify_math_assertion
    except ImportError:
        return MathGateOutcome(
            status="UNAVAILABLE",
            reason="Optional [math] extra (sympy) not importable to verify explicit math_assertions.",
        )

    checks: list[dict[str, Any]] = []
    for pair in assertions:
        if len(pair) != 2:
            checks.append({"lhs": str(pair), "rhs": "", "passed": False, "error": "Malformed assertion pair"})
            return MathGateOutcome(
                status="FAILED",
                reason="Chamber 3a math verification failed: malformed assertion pair (expected 2-tuple).",
                checks=tuple(checks),
            )
        lhs, rhs = str(pair[0]), str(pair[1])
        res = verify_math_assertion(lhs, rhs, rel_tol=rel_tol, abs_tol=abs_tol)
        checks.append(res.to_dict())
        if not res.passed:
            detail = res.error or f"lhs={res.lhs_value} vs rhs={res.rhs_value} (abs_diff={res.abs_diff})"
            return MathGateOutcome(
                status="FAILED",
                reason=f"Chamber 3a math verification rejected ({lhs!r} == {rhs!r}): {detail}",
                checks=tuple(checks),
            )

    return MathGateOutcome(
        status="PASSED",
        reason=f"Chamber 3a verified {len(checks)} symbolic/numeric assertion(s) via ssr_sympy_verifier.",
        checks=tuple(checks),
    )
