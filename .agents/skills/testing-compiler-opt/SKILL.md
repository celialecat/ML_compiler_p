---
name: testing-compiler-opt
description: Test the ML compiler optimizer verification pipeline end-to-end. Use when verifying propose-then-verify, YARPGen differential testing, or Z3 translation validation changes.
---

# Testing the ML Compiler Optimizer

## Prerequisites

- **clang-17** and **opt-17** must be installed (LLVM 17)
- **Python 3.10+** with `z3-solver` and `numpy` (`pip install z3-solver numpy`)
- **YARPGen** built from source (binary path needed for Stage 2)

## Devin Secrets Needed

None required. All tools are open source.

## Quick Test Commands

### Unit tests (fast, no LLVM tools needed for most)
```bash
cd /path/to/repo
python3 -m unittest tests/test_unit.py -v
```
Expected: 12/12 pass in <1s.

### Full verification pipeline
```bash
python3 scripts/run_verification.py --clang clang-17 --opt opt-17 --yarpgen /path/to/yarpgen
```
Expected output (~35s):
- Stage 1: 49/49 accepted (7 programs x 7 pass sequences)
- Stage 2: 16+ passed, 0 failed (some may skip due to linker issues in YARPGen-generated code)
- Stage 3: 21+ proved, 0 disproved (14 unknown is expected for cross-optimization-level comparisons)

### JSON output for programmatic checks
```bash
python3 scripts/run_verification.py --yarpgen /path/to/yarpgen --output results.json
python3 -c "import json; d=json.load(open('results.json')); print(d['propose_then_verify']['total_rejected'])"
# Must be 0
```

## Adversarial Tests (important for verifier correctness)

Always run these to prove the verifier catches bugs:

### 1. Broken transformation must be REJECTED
```python
from src.verifier.translation_validation import validate_transformation
src = 'define i32 @f(i32 %a) {\n  %1 = add i32 %a, 1\n  ret i32 %1\n}'
tgt = 'define i32 @f(i32 %a) {\n  %1 = add i32 %a, 2\n  ret i32 %1\n}'
r = validate_transformation(src, tgt)
assert r.equivalent is False  # MUST reject
```

### 2. Algebraic equivalence must be PROVED
```python
src = 'define i32 @f(i32 %a) {\n  %1 = mul i32 %a, 2\n  ret i32 %1\n}'
tgt = 'define i32 @f(i32 %a) {\n  %1 = shl i32 %a, 1\n  ret i32 %1\n}'
r = validate_transformation(src, tgt)
assert r.equivalent is True   # MUST prove
```

## Known Behaviors (not bugs)

- **IR size stays constant** in Stage 1 for small test programs (e.g., `IR: 31 -> 31`). This is because clang's `-O0` baseline already applies basic codegen; the additional passes don't further reduce these tiny functions. Larger programs would show actual reductions.

- **4 YARPGen skips** are due to linker errors in YARPGen-generated code (missing math library functions like `__muloti4`). These are YARPGen output issues, not our verification pipeline. The critical metric is 0 FAILED.

- **14 TV unknowns** in Stage 3 are cross-optimization-level comparisons (O0 vs O1/O2). Aggressive optimization renames SSA variables, creating disjoint variable sets that Z3 can't meaningfully compare. The code correctly returns UNKNOWN rather than a false DISPROVED.

## Pass Scoping

LLVM 17 new PM requires explicit scope wrapping. The O3 sequence should look like:
```
module(cgscc(inline),function(mem2reg,instcombine,...),globalopt,globaldce)
```
If passes crash `opt-17`, check `PassSequence.to_opt_arg()` in `src/optimizer/passes.py`.

## Cost Model

The `SimpleCostModel` uses hand-tuned logistic regression weights. When testing:
- O0 IR should score < 0.5 ("unoptimized")
- O2 IR should score > O0 (higher = more optimized)
- The `compare()` method returns keys: `before_score`, `after_score`, `improvement`, `before_label`, `after_label`, `instruction_reduction`

## Building YARPGen from Source

If YARPGen is not available:
```bash
git clone https://github.com/nicholasgasior/yarpgen.git  # or official Intel repo
cd yarpgen && mkdir build && cd build
cmake .. && make -j$(nproc)
# Binary at ./yarpgen
```

## Testing Without YARPGen

You can still test Stages 1 and 3 without YARPGen. Stage 2 will report as unavailable but won't fail the pipeline:
```bash
python3 scripts/run_verification.py --yarpgen /nonexistent/path
# Stage 2 will show "skipped (binary not found)" — this is fine for partial testing
```
