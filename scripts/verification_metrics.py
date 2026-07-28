#!/usr/bin/env python3
"""Aggregate verification metrics for the propose-then-verify pipeline.

Reports, over a sample of programs x candidate pass sequences:
  - verification success rate (accepted / total)
  - rejected-transformation rate
  - Z3 translation-validation outcome breakdown (proved / disproved / unknown)
  - differential-testing outcome breakdown
  - per-candidate verifier runtime (mean, median, p95)
  - verification overhead vs. plain compilation time
  - INVALID-optimization detection: a battery of *deliberately incorrect*
    transformations that a sound verifier MUST reject (measures soundness).

All numbers are measured, not assumed. Output is written to JSON.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.optimizer.passes import (
    O1, O2, O3, PassSequence, compile_c_to_ir, apply_passes,
)
from src.optimizer.propose import propose_and_verify, random_pass_sequence
from src.verifier.pipeline import verify_for_propose, verify_transformation


CANDIDATES = [
    O1, O2, O3,
    random_pass_sequence(seed=42),
    random_pass_sequence(seed=123),
    PassSequence(["instcombine", "simplifycfg", "dce"], name="minimal"),
    PassSequence(["mem2reg", "gvn", "dce", "instcombine"], name="gvn-chain"),
]


def measure_compile_time(prog: str, clang: str, reps: int = 3) -> float:
    times = []
    with tempfile.TemporaryDirectory() as td:
        for _ in range(reps):
            t0 = time.time()
            compile_c_to_ir(prog, os.path.join(td, "o0.ll"), "-O0", clang)
            times.append(time.time() - t0)
    return statistics.mean(times)


def soundness_check(programs: list[str], clang: str, opt_cmd: str) -> dict:
    """Feed known-INCORRECT transformations; a sound verifier rejects all.

    We pair each program's baseline IR with the optimized IR of a *different*
    program (a semantics-changing "transformation"). Correct behaviour is
    rejection (accepted == False).
    """
    rejected = 0
    total = 0
    details = []
    with tempfile.TemporaryDirectory() as td:
        irs = []
        for i, p in enumerate(programs):
            ir = os.path.join(td, f"p{i}.ll")
            if compile_c_to_ir(p, ir, "-O0", clang):
                irs.append((p, ir))
        for i in range(len(irs)):
            j = (i + 1) % len(irs)
            if i == j:
                continue
            (src_a, ir_a), (_, ir_b) = irs[i], irs[j]
            verdict = verify_transformation(src_a, ir_a, ir_b, clang=clang,
                                            n_diff_tests=20)
            total += 1
            if not verdict.accepted:
                rejected += 1
            details.append({"pair": (os.path.basename(src_a), i, j),
                            "accepted": verdict.accepted,
                            "method": verdict.method})
    return {
        "total_invalid_transforms": total,
        "correctly_rejected": rejected,
        "rejection_rate": rejected / max(total, 1),
        "details": details,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clang", default="clang-17")
    ap.add_argument("--opt", default="opt-17")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--n-programs", type=int, default=40)
    ap.add_argument("--output", default="runs/verification/metrics.json")
    args = ap.parse_args()

    progs = sorted(glob.glob(os.path.join(args.corpus, "*.c")))[: args.n_programs]
    if not progs:
        progs = sorted(glob.glob("tests/programs/*.c"))
    print(f"Sampling {len(progs)} programs x {len(CANDIDATES)} candidates")

    accepted = rejected = 0
    tv_proved = tv_disproved = tv_unknown = 0
    diff_pass = diff_fail = diff_unknown = 0
    verifier_times = []
    candidate_total = 0

    for k, prog in enumerate(progs):
        results = propose_and_verify(prog, CANDIDATES, verify_for_propose,
                                     clang=args.clang, opt_cmd=args.opt)
        for r in results:
            candidate_total += 1
            verifier_times.append(r.time_seconds)
            if r.accepted:
                accepted += 1
            else:
                rejected += 1
            m = r.verification_method
            if "z3-tv:True" in m:
                tv_proved += 1
            elif "z3-tv:False" in m:
                tv_disproved += 1
            else:
                tv_unknown += 1
            if "diff-test:True" in m:
                diff_pass += 1
            elif "diff-test:False" in m:
                diff_fail += 1
            else:
                diff_unknown += 1
        if (k + 1) % 10 == 0:
            print(f"  ...{k+1}/{len(progs)} programs", flush=True)

    # overhead vs plain compile (sample a few programs)
    compile_times = [measure_compile_time(p, args.clang) for p in progs[:10]]
    mean_compile = statistics.mean(compile_times) if compile_times else float("nan")

    print("Running soundness check (known-incorrect transforms)...")
    sound = soundness_check(progs[:15], args.clang, args.opt)

    metrics = {
        "n_programs": len(progs),
        "candidates_per_program": len(CANDIDATES),
        "total_candidates": candidate_total,
        "accepted": accepted,
        "rejected": rejected,
        "success_rate": accepted / max(candidate_total, 1),
        "rejection_rate": rejected / max(candidate_total, 1),
        "tv_proved": tv_proved, "tv_disproved": tv_disproved,
        "tv_unknown": tv_unknown,
        "diff_pass": diff_pass, "diff_fail": diff_fail,
        "diff_unknown": diff_unknown,
        "verifier_time_mean_s": statistics.mean(verifier_times),
        "verifier_time_median_s": statistics.median(verifier_times),
        "verifier_time_p95_s": sorted(verifier_times)[int(0.95 * len(verifier_times)) - 1],
        "mean_compile_time_s": mean_compile,
        "verification_overhead_x": statistics.mean(verifier_times) / max(mean_compile, 1e-6),
        "soundness": sound,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "soundness"}, indent=2))
    print(f"Soundness: {sound['correctly_rejected']}/{sound['total_invalid_transforms']} "
          f"invalid transforms rejected (rate={sound['rejection_rate']:.3f})")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
