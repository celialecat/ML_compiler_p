"""Unified verification pipeline: combines translation validation and differential testing.

The pipeline runs both verification methods and produces a combined verdict:
  1. Z3 Translation Validation (fast, symbolic, handles only simple IR)
  2. Differential Testing (slower, concrete execution, handles any compilable code)

A transformation is accepted only if BOTH methods agree it is correct
(or if one method returns "unknown" and the other says "correct").
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .differential import differential_test_ir
from .translation_validation import TVResult, validate_files


@dataclass
class VerificationVerdict:
    """Combined verdict from all verification methods."""
    accepted: bool
    tv_result: TVResult | None
    diff_test_passed: bool | None
    diff_test_total: int
    diff_test_failures: int
    summary: str

    @property
    def method(self) -> str:
        parts = []
        if self.tv_result is not None:
            parts.append(f"z3-tv:{self.tv_result.equivalent}")
        if self.diff_test_passed is not None:
            parts.append(f"diff-test:{self.diff_test_passed}")
        return "+".join(parts)


def verify_transformation(
    source_path: str,
    ir_before: str,
    ir_after: str,
    clang: str = "clang-17",
    n_diff_tests: int = 50,
    tv_timeout_ms: int = 5000,
) -> VerificationVerdict:
    """Run the full verification pipeline on a proposed transformation.

    Args:
        source_path: original C source file
        ir_before: path to baseline LLVM IR
        ir_after: path to optimized LLVM IR
        clang: clang binary to use
        n_diff_tests: number of differential test runs
        tv_timeout_ms: Z3 solver timeout in milliseconds

    Returns:
        VerificationVerdict with combined result
    """
    # Step 1: Translation Validation (Z3)
    tv_result = None
    try:
        tv_result = validate_files(ir_before, ir_after, tv_timeout_ms)
    except Exception:
        pass

    # Step 2: Differential Testing
    diff_passed = None
    diff_total = 0
    diff_failures = 0
    try:
        results = differential_test_ir(
            source_path, ir_before, ir_after,
            n_tests=n_diff_tests, clang=clang,
        )
        diff_total = len(results)
        diff_failures = sum(1 for r in results if not r.passed)
        diff_passed = (diff_failures == 0)
    except Exception:
        pass

    # Decision logic
    tv_ok = tv_result is not None and tv_result.equivalent is True
    tv_bad = tv_result is not None and tv_result.equivalent is False
    tv_unknown = tv_result is None or tv_result.equivalent is None

    diff_ok = diff_passed is True
    diff_bad = diff_passed is False
    diff_unknown = diff_passed is None

    if tv_bad:
        accepted = False
        summary = f"REJECTED by translation validation: {tv_result.detail}"
    elif diff_bad:
        accepted = False
        summary = f"REJECTED by differential testing: {diff_failures}/{diff_total} tests failed"
    elif tv_ok and diff_ok:
        accepted = True
        summary = f"ACCEPTED: TV proved equivalent + {diff_total}/{diff_total} diff tests passed"
    elif tv_ok and diff_unknown:
        accepted = True
        summary = f"ACCEPTED: TV proved equivalent (diff testing unavailable)"
    elif tv_unknown and diff_ok:
        accepted = True
        summary = f"ACCEPTED: {diff_total}/{diff_total} diff tests passed (TV inconclusive)"
    else:
        accepted = False
        summary = "REJECTED: neither verification method could confirm correctness"

    return VerificationVerdict(
        accepted=accepted,
        tv_result=tv_result,
        diff_test_passed=diff_passed,
        diff_test_total=diff_total,
        diff_test_failures=diff_failures,
        summary=summary,
    )


def verify_for_propose(source_path: str, ir_before: str, ir_after: str,
                       clang: str = "clang-17") -> tuple[bool, str, str]:
    """Wrapper matching the signature expected by propose_and_verify().

    Returns (passed, method, rejection_reason).
    """
    verdict = verify_transformation(source_path, ir_before, ir_after, clang=clang)
    return verdict.accepted, verdict.method, verdict.summary if not verdict.accepted else ""
