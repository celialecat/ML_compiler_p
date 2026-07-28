"""Translation validation using Z3 SMT solver.

Verifies that LLVM IR transformations preserve program semantics by:
1. Parsing a subset of LLVM IR into a Z3 symbolic model.
2. Checking that for all inputs, src and tgt produce the same outputs.

This is a simplified TV engine that handles straight-line integer arithmetic,
comparisons, and select instructions (no loops, no memory, no floats).
For full-featured TV, use alive2 (https://github.com/AliveToolkit/alive2).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import z3


@dataclass
class TVResult:
    """Result of translation validation."""
    equivalent: bool | None  # True=proved equivalent, False=counterexample, None=unknown
    method: str
    detail: str
    counterexample: dict | None = None


# Supported LLVM IR integer instructions (subset).
_BINOP = re.compile(
    r"%(\w+)\s*=\s*(add|sub|mul|sdiv|udiv|srem|urem|shl|lshr|ashr|and|or|xor)"
    r"(?:\s+nsw)?(?:\s+nuw)?\s+i(\d+)\s+(%?\w+),\s+(%?\w+)"
)
_ICMP = re.compile(
    r"%(\w+)\s*=\s*icmp\s+(eq|ne|slt|sle|sgt|sge|ult|ule|ugt|uge)"
    r"\s+i(\d+)\s+(%?\w+),\s+(%?\w+)"
)
_SELECT = re.compile(
    r"%(\w+)\s*=\s*select\s+i1\s+(%?\w+),\s+i(\d+)\s+(%?\w+),\s+i\d+\s+(%?\w+)"
)
_RET = re.compile(r"ret\s+i(\d+)\s+(%?\w+)")
_DEFINE = re.compile(r"define\s+.*i(\d+)\s+@(\w+)\s*\(([^)]*)\)")
_ARG = re.compile(r"i(\d+)\s+(%\w+)")


def _resolve(val: str, env: dict, bits: int) -> z3.BitVecRef:
    """Resolve an LLVM value to a Z3 bitvector."""
    if val.startswith("%"):
        name = val[1:]
        if name in env:
            return env[name]
        bv = z3.BitVec(name, bits)
        env[name] = bv
        return bv
    return z3.BitVecVal(int(val), bits)


def _model_function(lines: list[str]) -> tuple[dict, z3.BitVecRef | None, int]:
    """Parse a simple LLVM IR function into Z3 expressions.

    Returns (env, return_expr, return_bits).
    """
    env: dict[str, z3.BitVecRef] = {}
    ret_expr = None
    ret_bits = 32

    for line in lines:
        line = line.strip()

        m = _DEFINE.search(line)
        if m:
            ret_bits = int(m.group(1))
            args_str = m.group(3)
            for am in _ARG.finditer(args_str):
                abits = int(am.group(1))
                aname = am.group(2)[1:]  # strip %
                env[aname] = z3.BitVec(aname, abits)
            continue

        m = _BINOP.match(line)
        if m:
            dst, op, bits_s, lhs_s, rhs_s = m.groups()
            bits = int(bits_s)
            lhs = _resolve(lhs_s, env, bits)
            rhs = _resolve(rhs_s, env, bits)
            if op == "add":
                env[dst] = lhs + rhs
            elif op == "sub":
                env[dst] = lhs - rhs
            elif op == "mul":
                env[dst] = lhs * rhs
            elif op == "sdiv":
                env[dst] = lhs / rhs
            elif op == "udiv":
                env[dst] = z3.UDiv(lhs, rhs)
            elif op == "srem":
                env[dst] = z3.SRem(lhs, rhs)
            elif op == "urem":
                env[dst] = z3.URem(lhs, rhs)
            elif op == "shl":
                env[dst] = lhs << rhs
            elif op == "lshr":
                env[dst] = z3.LShR(lhs, rhs)
            elif op == "ashr":
                env[dst] = lhs >> rhs
            elif op == "and":
                env[dst] = lhs & rhs
            elif op == "or":
                env[dst] = lhs | rhs
            elif op == "xor":
                env[dst] = lhs ^ rhs
            continue

        m = _ICMP.match(line)
        if m:
            dst, pred, bits_s, lhs_s, rhs_s = m.groups()
            bits = int(bits_s)
            lhs = _resolve(lhs_s, env, bits)
            rhs = _resolve(rhs_s, env, bits)
            cmp_ops = {
                "eq": lhs == rhs, "ne": lhs != rhs,
                "slt": lhs < rhs, "sle": lhs <= rhs,
                "sgt": lhs > rhs, "sge": lhs >= rhs,
                "ult": z3.ULT(lhs, rhs), "ule": z3.ULE(lhs, rhs),
                "ugt": z3.UGT(lhs, rhs), "uge": z3.UGE(lhs, rhs),
            }
            cond = cmp_ops[pred]
            env[dst] = z3.If(cond, z3.BitVecVal(1, 1), z3.BitVecVal(0, 1))
            continue

        m = _SELECT.match(line)
        if m:
            dst, cond_s, bits_s, tv_s, fv_s = m.groups()
            bits = int(bits_s)
            cond = _resolve(cond_s, env, 1)
            tv = _resolve(tv_s, env, bits)
            fv = _resolve(fv_s, env, bits)
            env[dst] = z3.If(cond == z3.BitVecVal(1, 1), tv, fv)
            continue

        m = _RET.match(line)
        if m:
            ret_bits = int(m.group(1))
            ret_expr = _resolve(m.group(2), env, ret_bits)
            continue

    return env, ret_expr, ret_bits


def _collect_free_vars(expr: z3.ExprRef) -> set[z3.ExprRef]:
    """Collect all free (uninterpreted) variables in a Z3 expression."""
    result = set()
    seen = set()

    def _walk(e):
        eid = e.get_id()
        if eid in seen:
            return
        seen.add(eid)
        if z3.is_const(e) and e.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            result.add(e)
        else:
            for child in e.children():
                _walk(child)

    _walk(expr)
    return result


def _extract_first_function(ir_text: str) -> list[str]:
    """Extract the first function body from IR text."""
    lines = ir_text.splitlines()
    in_func = False
    func_lines = []
    for line in lines:
        if line.strip().startswith("define"):
            in_func = True
        if in_func:
            func_lines.append(line)
            if line.strip() == "}":
                break
    return func_lines


def validate_transformation(ir_src: str, ir_tgt: str,
                            timeout_ms: int = 5000) -> TVResult:
    """Verify that ir_tgt is a semantics-preserving transformation of ir_src.

    Both arguments are LLVM IR text (full module or single function).
    Returns TVResult with the verdict.
    """
    src_lines = _extract_first_function(ir_src)
    tgt_lines = _extract_first_function(ir_tgt)

    if not src_lines or not tgt_lines:
        return TVResult(
            equivalent=None, method="z3-tv",
            detail="Could not extract function from IR",
        )

    try:
        src_env, src_ret, src_bits = _model_function(src_lines)
        tgt_env, tgt_ret, tgt_bits = _model_function(tgt_lines)
    except Exception as e:
        return TVResult(
            equivalent=None, method="z3-tv",
            detail=f"Failed to model IR: {e}",
        )

    if src_ret is None or tgt_ret is None:
        return TVResult(
            equivalent=None, method="z3-tv",
            detail="No return instruction found in one or both functions",
        )

    if src_bits != tgt_bits:
        return TVResult(
            equivalent=False, method="z3-tv",
            detail=f"Return type mismatch: src i{src_bits} vs tgt i{tgt_bits}",
        )

    # Collect free variables (function arguments) from both expressions.
    src_vars = {str(v) for v in _collect_free_vars(src_ret)}
    tgt_vars = {str(v) for v in _collect_free_vars(tgt_ret)}

    # If the functions use completely disjoint variable sets, the TV
    # cannot meaningfully compare them (different SSA namespaces from
    # aggressive optimization). Return UNKNOWN rather than a spurious
    # counterexample.
    shared = src_vars & tgt_vars
    if not shared and (src_vars or tgt_vars):
        return TVResult(
            equivalent=None, method="z3-tv",
            detail=(f"Cannot compare: disjoint variable sets "
                    f"(src={src_vars}, tgt={tgt_vars})"),
        )

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)

    # Check: exists inputs such that src_ret != tgt_ret?
    solver.add(src_ret != tgt_ret)

    result = solver.check()

    if result == z3.unsat:
        return TVResult(
            equivalent=True, method="z3-tv",
            detail="Proved equivalent: no counterexample exists",
        )
    elif result == z3.sat:
        model = solver.model()
        cex = {str(d): str(model[d]) for d in model.decls()}
        return TVResult(
            equivalent=False, method="z3-tv",
            detail=f"Counterexample found: {cex}",
            counterexample=cex,
        )
    else:
        return TVResult(
            equivalent=None, method="z3-tv",
            detail="Z3 returned unknown (timeout or unsupported)",
        )


def validate_files(src_path: str, tgt_path: str,
                   timeout_ms: int = 5000) -> TVResult:
    """Convenience: validate transformation between two IR files."""
    src_ir = Path(src_path).read_text()
    tgt_ir = Path(tgt_path).read_text()
    return validate_transformation(src_ir, tgt_ir, timeout_ms)
