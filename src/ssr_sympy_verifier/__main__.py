"""CLI entry point for `ssr-sympy-verifier`."""

from __future__ import annotations

import argparse
import json

from .verifier import verify_math_assertion


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ssr-sympy-verifier",
        description="Verify lhs == rhs using an AST-sandboxed SymPy evaluator.",
    )
    parser.add_argument("lhs", help="Left-hand mathematical expression")
    parser.add_argument("rhs", help="Right-hand mathematical expression")
    parser.add_argument("--rel-tol", type=float, default=1e-6)
    parser.add_argument("--abs-tol", type=float, default=1e-9)
    args = parser.parse_args(argv)

    result = verify_math_assertion(args.lhs, args.rhs, rel_tol=args.rel_tol, abs_tol=args.abs_tol)
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
