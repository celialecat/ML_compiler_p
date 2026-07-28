"""LLVM optimization pass catalogue and sequencing.

Each pass is a named LLVM optimization that can be applied via `opt`.
The optimizer selects and sequences passes to improve performance
while preserving program semantics.
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path


# LLVM passes grouped by category (new pass manager names for LLVM 15+).
SCALAR_PASSES = [
    "instcombine",
    "reassociate",
    "gvn",
    "sccp",
    "dce",
    "adce",
    "dse",
    "licm",
    "loop-simplify",
    "indvars",
    "mem2reg",
    "simplifycfg",
    "early-cse",
    "bdce",
    "correlated-propagation",
]

LOOP_PASSES = [
    "loop-unroll",
    "loop-vectorize",
    "loop-rotate",
    "loop-idiom",
    "loop-deletion",
    "simple-loop-unswitch",
]

INTERPROCEDURAL_PASSES = [
    "inline",
    "argpromotion",
    "deadargelim",
    "globalopt",
    "globaldce",
    "ipsccp",
]

ALL_PASSES = SCALAR_PASSES + LOOP_PASSES + INTERPROCEDURAL_PASSES


@dataclass
class PassSequence:
    """An ordered sequence of LLVM optimization passes."""
    passes: list[str] = field(default_factory=list)
    name: str = "custom"

    # Passes requiring module scope in the new pass manager.
    _MODULE_PASSES = {"globalopt", "globaldce", "deadargelim", "ipsccp"}
    # Passes requiring cgscc scope.
    _CGSCC_PASSES = {"inline", "argpromotion"}

    def to_opt_arg(self) -> str:
        """Convert to an `opt -passes=...` argument string.

        Groups consecutive function-level passes together and wraps
        module/cgscc passes in the required scope adapters. The new PM
        doesn't allow mixing pass scopes inline, so we build a proper
        ``module(...)`` pipeline when interprocedural passes are present.
        """
        has_module = any(
            p in self._MODULE_PASSES or p in self._CGSCC_PASSES
            for p in self.passes
        )
        if not has_module:
            return ",".join(self.passes)

        # Build a module-level pipeline with proper nesting.
        segments: list[str] = []
        func_buf: list[str] = []

        def _flush_func():
            if func_buf:
                segments.append(f"function({','.join(func_buf)})")
                func_buf.clear()

        for p in self.passes:
            if p in self._MODULE_PASSES:
                _flush_func()
                segments.append(p)
            elif p in self._CGSCC_PASSES:
                _flush_func()
                segments.append(f"cgscc({p})")
            else:
                func_buf.append(p)
        _flush_func()

        return f"module({','.join(segments)})"

    def __repr__(self) -> str:
        return f"PassSequence({self.name}: {' -> '.join(self.passes)})"


# Pre-defined pass sequences corresponding to standard -O levels.
O0 = PassSequence([], name="O0")
O1 = PassSequence([
    "mem2reg", "instcombine", "simplifycfg", "early-cse",
    "reassociate", "gvn", "sccp", "dce",
], name="O1-approx")
O2 = PassSequence([
    "mem2reg", "instcombine", "simplifycfg", "early-cse",
    "reassociate", "gvn", "sccp", "adce", "dse", "licm",
    "loop-simplify", "indvars", "loop-rotate", "loop-unroll",
    "instcombine", "simplifycfg",
], name="O2-approx")
O3 = PassSequence([
    "inline", "mem2reg", "instcombine", "simplifycfg", "early-cse",
    "reassociate", "gvn", "sccp", "adce", "dse", "licm",
    "loop-simplify", "indvars", "loop-rotate", "loop-unroll",
    "loop-vectorize", "instcombine", "simplifycfg",
    "globalopt", "globaldce",
], name="O3-approx")

STANDARD_SEQUENCES = {"O0": O0, "O1": O1, "O2": O2, "O3": O3}


def compile_c_to_ir(source_path: str | Path, output_path: str | Path,
                    opt_level: str = "-O0", clang: str = "clang-17") -> bool:
    """Compile a C file to LLVM IR (textual)."""
    cmd = [clang, opt_level, "-emit-llvm", "-S", "-o", str(output_path),
           str(source_path)]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    return result.returncode == 0


def apply_passes(ir_path: str | Path, output_path: str | Path,
                 seq: PassSequence, opt_cmd: str = "opt-17") -> bool:
    """Apply a pass sequence to an LLVM IR file using `opt`."""
    if not seq.passes:
        # No passes: just copy
        Path(output_path).write_text(Path(ir_path).read_text())
        return True
    passes_arg = seq.to_opt_arg()
    cmd = [opt_cmd, f"-passes={passes_arg}", "-S",
           "-o", str(output_path), str(ir_path)]
    result = subprocess.run(cmd, capture_output=True, timeout=60)
    return result.returncode == 0


def apply_standard_opt(source_path: str | Path, output_path: str | Path,
                       level: str = "-O2", clang: str = "clang-17") -> bool:
    """Compile C source directly at a given optimization level."""
    cmd = [clang, level, "-emit-llvm", "-S", "-o", str(output_path),
           str(source_path)]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    return result.returncode == 0


def compile_ir_to_binary(ir_path: str | Path, output_path: str | Path,
                         clang: str = "clang-17") -> bool:
    """Compile LLVM IR to an executable binary."""
    cmd = [clang, "-o", str(output_path), str(ir_path), "-lm"]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    return result.returncode == 0


def compile_c_to_binary(source_path: str | Path, output_path: str | Path,
                        opt_level: str = "-O0", clang: str = "clang-17") -> bool:
    """Compile a C file directly to an executable binary."""
    cmd = [clang, opt_level, "-o", str(output_path), str(source_path), "-lm"]
    result = subprocess.run(cmd, capture_output=True, timeout=30)
    return result.returncode == 0


def count_ir_instructions(ir_path: str | Path) -> int:
    """Count the number of LLVM IR instructions in a file."""
    text = Path(ir_path).read_text()
    count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith(";") and not stripped.startswith("@") \
           and not stripped.startswith("!") and not stripped.startswith("target") \
           and not stripped.startswith("source_filename") \
           and not stripped.startswith("attributes") \
           and not stripped.startswith("declare") \
           and not stripped.startswith("define") \
           and not stripped.startswith("}") \
           and "=" in stripped:
            count += 1
    return count
