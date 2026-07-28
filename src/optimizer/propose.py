"""Propose-then-verify optimizer.

The optimizer proposes pass sequences (via heuristics or a cost model),
applies them, then delegates to the verifier to check correctness before
accepting the optimization.
"""
from __future__ import annotations

import random
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .passes import (
    ALL_PASSES, PassSequence, apply_passes, compile_c_to_ir,
    count_ir_instructions,
)


@dataclass
class OptimizationResult:
    """Result of one propose-then-verify cycle."""
    sequence: PassSequence
    accepted: bool
    ir_before_instructions: int
    ir_after_instructions: int
    verification_passed: bool
    verification_method: str
    speedup_estimate: float  # instructions_before / instructions_after
    time_seconds: float
    rejection_reason: str = ""

    @property
    def reduction_pct(self) -> float:
        if self.ir_before_instructions == 0:
            return 0.0
        return 100.0 * (1.0 - self.ir_after_instructions / self.ir_before_instructions)


def random_pass_sequence(min_len: int = 2, max_len: int = 8,
                         seed: int | None = None) -> PassSequence:
    """Generate a random pass sequence."""
    rng = random.Random(seed)
    length = rng.randint(min_len, max_len)
    passes = [rng.choice(ALL_PASSES) for _ in range(length)]
    return PassSequence(passes, name=f"random-{length}")


def mutate_sequence(seq: PassSequence, mutation_rate: float = 0.3,
                    seed: int | None = None) -> PassSequence:
    """Mutate a pass sequence: add, remove, or swap passes."""
    rng = random.Random(seed)
    new_passes = list(seq.passes)

    for i in range(len(new_passes)):
        if rng.random() < mutation_rate:
            new_passes[i] = rng.choice(ALL_PASSES)

    if rng.random() < mutation_rate and len(new_passes) < 12:
        pos = rng.randint(0, len(new_passes))
        new_passes.insert(pos, rng.choice(ALL_PASSES))

    if rng.random() < mutation_rate and len(new_passes) > 2:
        pos = rng.randint(0, len(new_passes) - 1)
        new_passes.pop(pos)

    return PassSequence(new_passes, name=f"mutated-{seq.name}")


def iterative_search(
    source_path: str | Path,
    verify_fn,
    n_iterations: int = 10,
    clang: str = "clang-17",
    opt_cmd: str = "opt-17",
    seed: int = 0,
) -> list[OptimizationResult]:
    """Hill-climbing search for the best verified pass sequence.

    Starts with a random sequence, then iteratively mutates the best
    accepted sequence to find better optimizations.
    """
    best_seq = random_pass_sequence(seed=seed)
    best_reduction = 0.0
    all_results = []

    for i in range(n_iterations):
        if i == 0:
            candidate = best_seq
        else:
            candidate = mutate_sequence(best_seq, seed=seed + i)
            candidate.name = f"iter-{i}"

        results = propose_and_verify(
            source_path, [candidate], verify_fn,
            clang=clang, opt_cmd=opt_cmd,
        )
        all_results.extend(results)

        for r in results:
            if r.accepted and r.reduction_pct > best_reduction:
                best_reduction = r.reduction_pct
                best_seq = r.sequence

    return all_results


def propose_and_verify(
    source_path: str | Path,
    sequences: list[PassSequence],
    verify_fn,
    clang: str = "clang-17",
    opt_cmd: str = "opt-17",
) -> list[OptimizationResult]:
    """Run propose-then-verify on multiple pass sequences.

    For each sequence:
      1. Compile source to IR at -O0 (baseline)
      2. Apply the pass sequence
      3. Verify correctness via `verify_fn`
      4. Measure instruction reduction

    Args:
        source_path: path to C source file
        sequences: list of PassSequence to try
        verify_fn: callable(source_path, ir_before, ir_after) -> (bool, str, str)
                   returns (passed, method, rejection_reason)
        clang: clang binary name
        opt_cmd: opt binary name

    Returns:
        list of OptimizationResult, one per sequence
    """
    results = []

    with tempfile.TemporaryDirectory() as tmpdir:
        ir_baseline = Path(tmpdir) / "baseline.ll"
        if not compile_c_to_ir(source_path, ir_baseline, "-O0", clang):
            return results

        n_before = count_ir_instructions(ir_baseline)

        for seq in sequences:
            t0 = time.time()
            ir_opt = Path(tmpdir) / f"opt_{seq.name}.ll"
            ok = apply_passes(ir_baseline, ir_opt, seq, opt_cmd)

            if not ok:
                results.append(OptimizationResult(
                    sequence=seq, accepted=False,
                    ir_before_instructions=n_before, ir_after_instructions=n_before,
                    verification_passed=False, verification_method="opt-failed",
                    speedup_estimate=1.0, time_seconds=time.time() - t0,
                    rejection_reason="opt returned non-zero exit code",
                ))
                continue

            n_after = count_ir_instructions(ir_opt)

            passed, method, reason = verify_fn(
                str(source_path), str(ir_baseline), str(ir_opt)
            )

            speedup = n_before / max(n_after, 1)

            results.append(OptimizationResult(
                sequence=seq,
                accepted=passed,
                ir_before_instructions=n_before,
                ir_after_instructions=n_after,
                verification_passed=passed,
                verification_method=method,
                speedup_estimate=speedup,
                time_seconds=time.time() - t0,
                rejection_reason=reason if not passed else "",
            ))

    return results
