"""Differential testing: compile two versions, run on same inputs, compare outputs.

Supports two modes:
  1. Source-level: compile the same C source at two opt levels, compare outputs.
  2. IR-level: compile baseline IR and optimized IR, compare outputs.

Also integrates YARPGen for automated random program generation.
"""
from __future__ import annotations

import os
import random
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DiffTestResult:
    """Result of one differential test run."""
    input_data: str
    output_ref: str
    output_opt: str
    return_code_ref: int
    return_code_opt: int
    passed: bool
    error: str = ""

    @property
    def mismatch_detail(self) -> str:
        if self.passed:
            return ""
        parts = []
        if self.return_code_ref != self.return_code_opt:
            parts.append(f"exit codes differ: ref={self.return_code_ref} opt={self.return_code_opt}")
        if self.output_ref != self.output_opt:
            parts.append(f"stdout differs:\n  ref: {self.output_ref[:200]}\n  opt: {self.output_opt[:200]}")
        return "; ".join(parts) if parts else self.error


def run_binary(binary_path: str, input_data: str = "",
               timeout: float = 5.0) -> tuple[str, int]:
    """Run a binary and return (stdout, return_code)."""
    try:
        result = subprocess.run(
            [binary_path], input=input_data, capture_output=True,
            text=True, timeout=timeout,
        )
        return result.stdout, result.returncode
    except subprocess.TimeoutExpired:
        return "<timeout>", -1
    except Exception as e:
        return f"<error: {e}>", -1


def differential_test_binaries(ref_binary: str, opt_binary: str,
                               inputs: list[str]) -> list[DiffTestResult]:
    """Run differential tests between two compiled binaries."""
    results = []
    for inp in inputs:
        out_ref, rc_ref = run_binary(ref_binary, inp)
        out_opt, rc_opt = run_binary(opt_binary, inp)
        passed = (out_ref == out_opt) and (rc_ref == rc_opt)
        results.append(DiffTestResult(
            input_data=inp, output_ref=out_ref, output_opt=out_opt,
            return_code_ref=rc_ref, return_code_opt=rc_opt, passed=passed,
        ))
    return results


def differential_test_c_source(
    source_path: str | Path,
    opt_level_ref: str = "-O0",
    opt_level_opt: str = "-O2",
    n_tests: int = 100,
    clang: str = "clang-17",
) -> list[DiffTestResult]:
    """Compile the same C source at two opt levels and compare outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ref_bin = os.path.join(tmpdir, "ref")
        opt_bin = os.path.join(tmpdir, "opt")

        cmd_ref = [clang, opt_level_ref, "-o", ref_bin, str(source_path), "-lm"]
        cmd_opt = [clang, opt_level_opt, "-o", opt_bin, str(source_path), "-lm"]

        r1 = subprocess.run(cmd_ref, capture_output=True, timeout=30)
        r2 = subprocess.run(cmd_opt, capture_output=True, timeout=30)

        if r1.returncode != 0 or r2.returncode != 0:
            return [DiffTestResult(
                input_data="", output_ref="", output_opt="",
                return_code_ref=r1.returncode, return_code_opt=r2.returncode,
                passed=False, error="compilation failed",
            )]

        inputs = ["" for _ in range(n_tests)]
        return differential_test_binaries(ref_bin, opt_bin, inputs)


def differential_test_ir(
    source_path: str | Path,
    ir_baseline: str | Path,
    ir_optimized: str | Path,
    n_tests: int = 50,
    clang: str = "clang-17",
) -> list[DiffTestResult]:
    """Compile baseline and optimized IR, compare execution outputs."""
    with tempfile.TemporaryDirectory() as tmpdir:
        ref_bin = os.path.join(tmpdir, "ref")
        opt_bin = os.path.join(tmpdir, "opt")

        r1 = subprocess.run(
            [clang, "-o", ref_bin, str(ir_baseline), "-lm"],
            capture_output=True, timeout=30,
        )
        r2 = subprocess.run(
            [clang, "-o", opt_bin, str(ir_optimized), "-lm"],
            capture_output=True, timeout=30,
        )

        if r1.returncode != 0 or r2.returncode != 0:
            return [DiffTestResult(
                input_data="", output_ref="", output_opt="",
                return_code_ref=r1.returncode, return_code_opt=r2.returncode,
                passed=False, error="IR compilation to binary failed",
            )]

        inputs = ["" for _ in range(n_tests)]
        return differential_test_binaries(ref_bin, opt_bin, inputs)


class YARPGenTester:
    """Generate random C programs with YARPGen and test compiler correctness."""

    def __init__(self, yarpgen_path: str = "yarpgen", clang: str = "clang-17"):
        self.yarpgen_path = yarpgen_path
        self.clang = clang

    def available(self) -> bool:
        try:
            r = subprocess.run([self.yarpgen_path, "--version"],
                               capture_output=True, timeout=5)
            return r.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def generate_and_test(
        self,
        opt_level_ref: str = "-O0",
        opt_level_opt: str = "-O2",
        n_programs: int = 10,
        seed_start: int = 1,
    ) -> list[dict]:
        """Generate random programs and test compiler at two opt levels.

        Returns a list of dicts with keys:
            seed, passed, ref_output, opt_output, ref_rc, opt_rc, error
        """
        results = []
        for i in range(n_programs):
            seed = seed_start + i
            result = self._test_one(seed, opt_level_ref, opt_level_opt)
            results.append(result)
        return results

    def _test_one(self, seed: int, opt_ref: str, opt_opt: str) -> dict:
        with tempfile.TemporaryDirectory() as tmpdir:
            gen_cmd = [self.yarpgen_path, f"--seed={seed}",
                       "--std=c", f"--out-dir={tmpdir}"]
            r = subprocess.run(gen_cmd, capture_output=True, timeout=30)
            if r.returncode != 0:
                return {"seed": seed, "passed": None,
                        "error": f"yarpgen failed: {r.stderr.decode()[:200]}"}

            driver = os.path.join(tmpdir, "driver.c")
            func = os.path.join(tmpdir, "func.c")

            if not os.path.exists(driver) or not os.path.exists(func):
                return {"seed": seed, "passed": None,
                        "error": "yarpgen did not produce expected files"}

            ref_bin = os.path.join(tmpdir, "ref")
            opt_bin = os.path.join(tmpdir, "opt")

            r_ref = subprocess.run(
                [self.clang, opt_ref, "-o", ref_bin, driver, func, "-lm", "-w"],
                capture_output=True, timeout=30,
            )
            r_opt = subprocess.run(
                [self.clang, opt_opt, "-o", opt_bin, driver, func, "-lm", "-w"],
                capture_output=True, timeout=30,
            )

            if r_ref.returncode != 0:
                return {"seed": seed, "passed": None,
                        "error": f"ref compilation failed: {r_ref.stderr.decode()[:200]}"}
            if r_opt.returncode != 0:
                return {"seed": seed, "passed": None,
                        "error": f"opt compilation failed: {r_opt.stderr.decode()[:200]}"}

            out_ref, rc_ref = run_binary(ref_bin, timeout=10.0)
            out_opt, rc_opt = run_binary(opt_bin, timeout=10.0)

            passed = (out_ref == out_opt) and (rc_ref == rc_opt)
            return {
                "seed": seed,
                "passed": passed,
                "ref_output": out_ref[:500],
                "opt_output": out_opt[:500],
                "ref_rc": rc_ref,
                "opt_rc": rc_opt,
                "error": "" if passed else "output mismatch",
            }
