#!/usr/bin/env python3
"""End-to-end verification of the ML compiler optimizer.

Runs three verification stages:
  1. Propose-then-verify: proposes custom pass sequences, verifies each one.
  2. YARPGen differential testing: generates random programs, tests -O0 vs -O2.
  3. Translation validation: Z3-based proof that simple IR transformations
     preserve semantics.

Usage:
    python scripts/run_verification.py [--clang clang-17] [--yarpgen /path/to/yarpgen]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.optimizer.passes import (
    O1, O2, O3, PassSequence, compile_c_to_ir, apply_passes,
    count_ir_instructions, apply_standard_opt,
)
from src.optimizer.propose import (
    OptimizationResult, propose_and_verify, random_pass_sequence,
)
from src.verifier.differential import YARPGenTester, differential_test_c_source
from src.verifier.translation_validation import validate_files
from src.verifier.pipeline import verify_for_propose


def banner(title: str) -> None:
    width = 70
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def run_propose_then_verify(programs: list[str], clang: str, opt_cmd: str) -> dict:
    """Stage 1: Propose pass sequences, verify each one."""
    banner("STAGE 1: Propose-then-Verify")
    print(f"Testing {len(programs)} programs with custom + standard pass sequences\n")

    all_results = {}
    total_accepted = 0
    total_rejected = 0
    total_tested = 0

    for prog_path in programs:
        prog_name = os.path.basename(prog_path)
        print(f"--- {prog_name} ---")

        sequences = [
            O1, O2, O3,
            random_pass_sequence(seed=42),
            random_pass_sequence(seed=123),
            PassSequence(["instcombine", "simplifycfg", "dce"], name="minimal"),
            PassSequence(["mem2reg", "gvn", "dce", "instcombine"], name="gvn-chain"),
        ]

        results = propose_and_verify(
            prog_path, sequences, verify_for_propose,
            clang=clang, opt_cmd=opt_cmd,
        )

        for r in results:
            total_tested += 1
            status = "ACCEPTED" if r.accepted else "REJECTED"
            if r.accepted:
                total_accepted += 1
            else:
                total_rejected += 1
            print(f"  {r.sequence.name:20s}  {status:8s}  "
                  f"IR: {r.ir_before_instructions} -> {r.ir_after_instructions} "
                  f"({r.reduction_pct:+.1f}%)  "
                  f"verify={r.verification_method}  "
                  f"{r.time_seconds:.2f}s"
                  + (f"  reason={r.rejection_reason[:60]}" if r.rejection_reason else ""))

        all_results[prog_name] = [
            {"seq": r.sequence.name, "accepted": r.accepted,
             "before": r.ir_before_instructions, "after": r.ir_after_instructions,
             "method": r.verification_method, "reason": r.rejection_reason}
            for r in results
        ]

    print(f"\nSummary: {total_accepted}/{total_tested} accepted, "
          f"{total_rejected}/{total_tested} rejected")
    return {
        "total_tested": total_tested,
        "total_accepted": total_accepted,
        "total_rejected": total_rejected,
        "details": all_results,
    }


def run_yarpgen_testing(yarpgen_path: str, clang: str) -> dict:
    """Stage 2: YARPGen differential testing."""
    banner("STAGE 2: YARPGen Differential Testing")

    tester = YARPGenTester(yarpgen_path=yarpgen_path, clang=clang)

    if not tester.available():
        print(f"YARPGen not found at {yarpgen_path} -- skipping")
        return {"available": False, "skipped": True}

    n_programs = 20
    print(f"Generating {n_programs} random C programs, testing -O0 vs -O2\n")

    results = tester.generate_and_test(
        opt_level_ref="-O0",
        opt_level_opt="-O2",
        n_programs=n_programs,
        seed_start=1,
    )

    passed = sum(1 for r in results if r.get("passed") is True)
    failed = sum(1 for r in results if r.get("passed") is False)
    skipped_tests = sum(1 for r in results if r.get("passed") is None)

    for r in results:
        seed = r["seed"]
        if r["passed"] is True:
            print(f"  seed={seed:4d}  PASSED")
        elif r["passed"] is False:
            print(f"  seed={seed:4d}  FAILED  {r.get('error', '')[:60]}")
        else:
            print(f"  seed={seed:4d}  SKIP    {r.get('error', '')[:60]}")

    print(f"\nSummary: {passed} passed, {failed} failed, {skipped_tests} skipped "
          f"out of {n_programs}")

    return {
        "available": True,
        "n_programs": n_programs,
        "passed": passed,
        "failed": failed,
        "skipped_tests": skipped_tests,
        "details": results,
    }


def run_translation_validation(programs: list[str], clang: str,
                               opt_cmd: str) -> dict:
    """Stage 3: Z3-based translation validation on IR transformations."""
    banner("STAGE 3: Z3 Translation Validation")
    print("Verifying that specific LLVM pass sequences preserve semantics\n")

    results = {}
    total_proved = 0
    total_disproved = 0
    total_unknown = 0

    for prog_path in programs:
        prog_name = os.path.basename(prog_path)
        print(f"--- {prog_name} ---")

        with tempfile.TemporaryDirectory() as tmpdir:
            ir_o0 = os.path.join(tmpdir, "o0.ll")
            ir_o2 = os.path.join(tmpdir, "o2.ll")
            ir_custom = os.path.join(tmpdir, "custom.ll")

            if not compile_c_to_ir(prog_path, ir_o0, "-O0", clang):
                print(f"  Failed to compile {prog_name} to IR")
                continue

            test_cases = [
                ("-O0 vs -O2", "-O2"),
                ("-O0 vs -O1", "-O1"),
            ]

            for label, level in test_cases:
                ir_opt = os.path.join(tmpdir, f"opt_{level}.ll")
                if apply_standard_opt(prog_path, ir_opt, level, clang):
                    tv = validate_files(ir_o0, ir_opt)
                    status = {True: "PROVED", False: "DISPROVED", None: "UNKNOWN"}[tv.equivalent]
                    if tv.equivalent is True:
                        total_proved += 1
                    elif tv.equivalent is False:
                        total_disproved += 1
                    else:
                        total_unknown += 1
                    print(f"  {label:20s}  {status:10s}  {tv.detail[:60]}")

            custom_seqs = [
                PassSequence(["instcombine"], name="instcombine-only"),
                PassSequence(["mem2reg", "instcombine"], name="mem2reg+ic"),
                PassSequence(["mem2reg", "instcombine", "simplifycfg", "dce"],
                             name="basic-chain"),
            ]

            for seq in custom_seqs:
                ir_out = os.path.join(tmpdir, f"custom_{seq.name}.ll")
                if apply_passes(ir_o0, ir_out, seq, opt_cmd):
                    tv = validate_files(ir_o0, ir_out)
                    status = {True: "PROVED", False: "DISPROVED", None: "UNKNOWN"}[tv.equivalent]
                    if tv.equivalent is True:
                        total_proved += 1
                    elif tv.equivalent is False:
                        total_disproved += 1
                    else:
                        total_unknown += 1
                    print(f"  {seq.name:20s}  {status:10s}  {tv.detail[:60]}")

    print(f"\nSummary: {total_proved} proved, {total_disproved} disproved, "
          f"{total_unknown} unknown")
    return {
        "proved": total_proved,
        "disproved": total_disproved,
        "unknown": total_unknown,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="ML Compiler Optimizer Verification")
    ap.add_argument("--clang", default="clang-17", help="clang binary")
    ap.add_argument("--opt", default="opt-17", help="opt binary")
    ap.add_argument("--yarpgen", default="yarpgen",
                    help="path to yarpgen binary (default: yarpgen on PATH)")
    ap.add_argument("--output", default=None, help="JSON output file")
    args = ap.parse_args()

    test_dir = os.path.join(os.path.dirname(__file__), "..", "tests", "programs")
    programs = sorted([
        os.path.join(test_dir, f)
        for f in os.listdir(test_dir) if f.endswith(".c")
    ])

    if not programs:
        print("No test programs found!")
        sys.exit(1)

    print(f"Found {len(programs)} test programs: {[os.path.basename(p) for p in programs]}")

    t0 = time.time()

    r1 = run_propose_then_verify(programs, args.clang, args.opt)
    r2 = run_yarpgen_testing(args.yarpgen, args.clang)
    r3 = run_translation_validation(programs, args.clang, args.opt)

    elapsed = time.time() - t0

    banner("FINAL REPORT")
    print(f"Stage 1 (Propose-then-Verify): {r1['total_accepted']}/{r1['total_tested']} accepted")
    if r2.get("available"):
        print(f"Stage 2 (YARPGen):             {r2.get('passed', 0)}/{r2.get('n_programs', 0)} passed")
    else:
        print("Stage 2 (YARPGen):             skipped (binary not found)")
    print(f"Stage 3 (Translation Valid.):  {r3['proved']} proved, "
          f"{r3['disproved']} disproved, {r3['unknown']} unknown")
    print(f"\nTotal time: {elapsed:.1f}s")

    if args.output:
        report = {
            "propose_then_verify": r1,
            "yarpgen": r2,
            "translation_validation": r3,
            "elapsed_seconds": elapsed,
        }
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
