"""Extract features from LLVM IR for the program encoder.

Converts LLVM IR text into a numerical feature vector that captures
both structural and semantic properties of the program.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass


@dataclass
class IRFeatures:
    """Feature vector extracted from LLVM IR."""
    n_instructions: int
    n_basic_blocks: int
    n_functions: int
    n_phi_nodes: int
    n_branches: int
    n_calls: int
    n_loads: int
    n_stores: int
    n_allocs: int
    n_geps: int
    n_binary_ops: int
    n_cmp: int
    n_select: int
    n_ret: int
    opcode_histogram: dict[str, int]
    type_histogram: dict[str, int]
    avg_bb_size: float
    max_bb_size: int

    def to_vector(self) -> list[float]:
        """Convert to a flat numerical vector (14 dimensions)."""
        return [
            float(self.n_instructions),
            float(self.n_basic_blocks),
            float(self.n_functions),
            float(self.n_phi_nodes),
            float(self.n_branches),
            float(self.n_calls),
            float(self.n_loads),
            float(self.n_stores),
            float(self.n_allocs),
            float(self.n_geps),
            float(self.n_binary_ops),
            float(self.n_cmp),
            float(self.avg_bb_size),
            float(self.max_bb_size),
        ]


# Regex patterns for LLVM IR parsing.
_OPCODE = re.compile(r"^\s+%\w+\s*=\s*(\w+)")
_BB_LABEL = re.compile(r"^(\w[\w.]*):$")
_DEFINE = re.compile(r"^define\s+")
_CALL = re.compile(r"\bcall\b")
_PHI = re.compile(r"\bphi\b")
_BRANCH = re.compile(r"^\s+br\b")
_LOAD = re.compile(r"\bload\b")
_STORE = re.compile(r"^\s+store\b")
_ALLOCA = re.compile(r"\balloca\b")
_GEP = re.compile(r"\bgetelementptr\b")
_RET = re.compile(r"^\s+ret\b")
_BINOPS = {"add", "sub", "mul", "sdiv", "udiv", "srem", "urem",
           "fadd", "fsub", "fmul", "fdiv", "frem",
           "shl", "lshr", "ashr", "and", "or", "xor"}
_CMP = {"icmp", "fcmp"}
_TYPE = re.compile(r"\bi(\d+)\b|float|double|ptr|\[\d+ x ")


def extract_features(ir_text: str) -> IRFeatures:
    """Extract structural features from LLVM IR text."""
    opcodes: Counter[str] = Counter()
    types: Counter[str] = Counter()
    bb_sizes: list[int] = []
    current_bb_size = 0

    n_instructions = 0
    n_bbs = 0
    n_functions = 0
    n_phi = 0
    n_branches = 0
    n_calls = 0
    n_loads = 0
    n_stores = 0
    n_allocs = 0
    n_geps = 0
    n_binops = 0
    n_cmp = 0
    n_select = 0
    n_ret = 0

    for line in ir_text.splitlines():
        stripped = line.strip()

        if _DEFINE.match(stripped):
            n_functions += 1
            if current_bb_size > 0:
                bb_sizes.append(current_bb_size)
            current_bb_size = 0
            n_bbs += 1
            continue

        if _BB_LABEL.match(stripped):
            if current_bb_size > 0:
                bb_sizes.append(current_bb_size)
            current_bb_size = 0
            n_bbs += 1
            continue

        m = _OPCODE.match(line)
        if m:
            op = m.group(1)
            opcodes[op] += 1
            n_instructions += 1
            current_bb_size += 1

            if op in _BINOPS:
                n_binops += 1
            if op in _CMP:
                n_cmp += 1
            if op == "select":
                n_select += 1

        if _PHI.search(stripped):
            n_phi += 1
        if _BRANCH.match(line):
            n_branches += 1
            n_instructions += 1
            current_bb_size += 1
        if _CALL.search(stripped) and not stripped.startswith(";"):
            n_calls += 1
        if _LOAD.search(stripped):
            n_loads += 1
        if _STORE.match(line):
            n_stores += 1
            n_instructions += 1
            current_bb_size += 1
        if _ALLOCA.search(stripped):
            n_allocs += 1
        if _GEP.search(stripped):
            n_geps += 1
        if _RET.match(line):
            n_ret += 1
            n_instructions += 1
            current_bb_size += 1

        for tm in _TYPE.finditer(stripped):
            types[tm.group(0)] += 1

    if current_bb_size > 0:
        bb_sizes.append(current_bb_size)

    avg_bb = sum(bb_sizes) / max(len(bb_sizes), 1)
    max_bb = max(bb_sizes) if bb_sizes else 0

    return IRFeatures(
        n_instructions=n_instructions,
        n_basic_blocks=n_bbs,
        n_functions=n_functions,
        n_phi_nodes=n_phi,
        n_branches=n_branches,
        n_calls=n_calls,
        n_loads=n_loads,
        n_stores=n_stores,
        n_allocs=n_allocs,
        n_geps=n_geps,
        n_binary_ops=n_binops,
        n_cmp=n_cmp,
        n_select=n_select,
        n_ret=n_ret,
        opcode_histogram=dict(opcodes),
        type_histogram=dict(types),
        avg_bb_size=avg_bb,
        max_bb_size=max_bb,
    )
