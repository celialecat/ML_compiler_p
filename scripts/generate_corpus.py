#!/usr/bin/env python3
"""Generate a reproducible corpus of C programs for representation learning.

We need a *diverse* set of compilable C programs so that the self-supervised
encoder has (a) many distinct program identities and (b) several optimization
views (-O0..-O3) per program. Two sources are combined:

1. **Procedural generator** (this file): seeded templates across structural
   families (straight-line arithmetic, bitwise, single loops, nested loops,
   branch chains, recursion, array/memory). Every program is a deterministic
   function of its integer seed, so the corpus is fully reproducible.

2. **YARPGen** (optional, ``--yarpgen``): real random C/C++ generator used for
   differential compiler testing (Livinskii et al., OOPSLA 2020). Adds realistic,
   larger programs.

Usage:
    python scripts/generate_corpus.py --out data/corpus --n-per-family 80 --seed 0
    python scripts/generate_corpus.py --out data/corpus --yarpgen /path/to/yarpgen --n-yarpgen 100

The output directory contains ``prog_XXXXX.c`` files plus ``manifest.json``
recording the family and seed of each program.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

FAMILIES = [
    "arith", "bitwise", "loop", "nested_loop",
    "branch", "recursion", "array", "mixed",
]


def _expr(rng: random.Random, vars_: list[str], depth: int) -> str:
    """Build a random integer arithmetic expression of bounded depth."""
    if depth <= 0 or rng.random() < 0.3:
        if rng.random() < 0.5 and vars_:
            return rng.choice(vars_)
        return str(rng.randint(1, 9))
    op = rng.choice(["+", "-", "*"])
    return f"({_expr(rng, vars_, depth-1)} {op} {_expr(rng, vars_, depth-1)})"


def _bitexpr(rng: random.Random, vars_: list[str], depth: int) -> str:
    if depth <= 0 or rng.random() < 0.3:
        if rng.random() < 0.5 and vars_:
            return rng.choice(vars_)
        return str(rng.randint(1, 31))
    op = rng.choice(["&", "|", "^", "<<", ">>"])
    a = _bitexpr(rng, vars_, depth - 1)
    b = _bitexpr(rng, vars_, depth - 1)
    if op in ("<<", ">>"):
        b = str(rng.randint(1, 5))
    return f"({a} {op} {b})"


def gen_arith(rng: random.Random) -> str:
    n = rng.randint(2, 4)
    params = [f"a{i}" for i in range(n)]
    sig = ", ".join(f"int {p}" for p in params)
    body = []
    cur = list(params)
    for i in range(rng.randint(2, 6)):
        v = f"t{i}"
        body.append(f"    int {v} = {_expr(rng, cur, rng.randint(2,3))};")
        cur.append(v)
    body.append(f"    return {_expr(rng, cur, 2)};")
    return _wrap(f"int compute({sig})", body, params)


def gen_bitwise(rng: random.Random) -> str:
    n = rng.randint(2, 3)
    params = [f"a{i}" for i in range(n)]
    sig = ", ".join(f"int {p}" for p in params)
    body = []
    cur = list(params)
    for i in range(rng.randint(2, 6)):
        v = f"t{i}"
        body.append(f"    int {v} = {_bitexpr(rng, cur, rng.randint(2,3))};")
        cur.append(v)
    body.append(f"    return {_expr(rng, cur, 2)};")
    return _wrap(f"int compute({sig})", body, params)


def gen_loop(rng: random.Random) -> str:
    bound = rng.randint(4, 64)
    op = rng.choice(["+=", "-=", "*=", "^="])
    init = rng.randint(0, 3)
    step_expr = _expr(rng, ["i", "n"], 2)
    body = [
        f"    int acc = {init};",
        f"    for (int i = 0; i < n; i++) {{",
        f"        acc {op} {step_expr};",
        f"    }}",
        f"    return acc;",
    ]
    return _wrap("int compute(int n)", body, ["n"], default_args=[bound])


def gen_nested_loop(rng: random.Random) -> str:
    op = rng.choice(["+=", "^=", "+="])
    body = [
        "    int acc = 0;",
        "    for (int i = 0; i < n; i++) {",
        "        for (int j = 0; j < m; j++) {",
        f"            acc {op} {_expr(rng, ['i','j','n','m'], 2)};",
        "        }",
        "    }",
        "    return acc;",
    ]
    return _wrap("int compute(int n, int m)", body, ["n", "m"],
                 default_args=[rng.randint(3, 12), rng.randint(3, 12)])


def gen_branch(rng: random.Random) -> str:
    params = ["a", "b", "c"]
    body = ["    int r = 0;"]
    for i in range(rng.randint(2, 5)):
        cond = f"{rng.choice(params)} {rng.choice(['>','<','==','>=','<='])} {rng.choice(params)}"
        body.append(f"    if ({cond}) r {rng.choice(['+=','-=','^='])} {_expr(rng, params, 2)};")
        body.append(f"    else r {rng.choice(['+=','-='])} {rng.randint(1,9)};")
    body.append("    return r;")
    return _wrap("int compute(int a, int b, int c)", body, params,
                 default_args=[rng.randint(-5, 5) for _ in range(3)])


def gen_recursion(rng: random.Random) -> str:
    op = rng.choice(["+", "*", "^"])
    helper = [
        "static int rec(int n) {",
        "    if (n <= 1) return 1;",
        f"    return (n {op} rec(n - 1)) & 0x7fffffff;",
        "}",
    ]
    body = ["    return rec(n);"]
    return _wrap("int compute(int n)", body, ["n"],
                 default_args=[rng.randint(3, 15)], extra="\n".join(helper))


def gen_array(rng: random.Random) -> str:
    size = rng.randint(4, 32)
    op = rng.choice(["+=", "^=", "+="])
    body = [
        f"    int arr[{size}];",
        f"    for (int i = 0; i < {size}; i++) arr[i] = (i * {rng.randint(1,7)} + n) & 0xff;",
        "    int acc = 0;",
        f"    for (int i = 0; i < {size}; i++) acc {op} arr[i];",
        "    return acc;",
    ]
    return _wrap("int compute(int n)", body, ["n"], default_args=[rng.randint(1, 9)])


def gen_mixed(rng: random.Random) -> str:
    gens = [gen_arith, gen_loop, gen_branch, gen_array]
    body = [
        "    int acc = 0;",
        f"    for (int i = 0; i < n; i++) {{",
        f"        if ((i & 1) == 0) acc += {_expr(rng, ['i','n'], 2)};",
        f"        else acc ^= {_bitexpr(rng, ['i','n'], 2)};",
        "    }",
        "    return acc;",
    ]
    return _wrap("int compute(int n)", body, ["n"], default_args=[rng.randint(4, 40)])


def _wrap(signature: str, body: list[str], params: list[str],
          default_args: list[int] | None = None, extra: str = "") -> str:
    """Wrap a generated function with a main() that calls it (creates call edges)."""
    if default_args is None:
        default_args = [random.randint(1, 9) for _ in params]
    call_args = ", ".join(str(a) for a in default_args)
    lines = ["#include <stdio.h>", ""]
    if extra:
        lines += [extra, ""]
    lines += [signature + " {", *body, "}", ""]
    lines += [
        "int main(void) {",
        f"    volatile int r = compute({call_args});",
        '    printf("%d\\n", r);',
        "    return 0;",
        "}",
        "",
    ]
    return "\n".join(lines)


GENERATORS = {
    "arith": gen_arith, "bitwise": gen_bitwise, "loop": gen_loop,
    "nested_loop": gen_nested_loop, "branch": gen_branch,
    "recursion": gen_recursion, "array": gen_array, "mixed": gen_mixed,
}


def _compiles(src: str, clang: str = "clang-17") -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as f:
        f.write(src)
        path = f.name
    try:
        r = subprocess.run([clang, "-fsyntax-only", path],
                           capture_output=True, text=True)
        return r.returncode == 0
    finally:
        Path(path).unlink(missing_ok=True)


def run_yarpgen(yarpgen: str, n: int, out: Path, manifest: list, start_id: int,
                clang: str) -> int:
    """Generate n programs with YARPGen, flattening them into single .c files."""
    pid = start_id
    for k in range(n):
        with tempfile.TemporaryDirectory() as td:
            r = subprocess.run([yarpgen, "--std=c", "-o", td, f"--seed={k}"],
                               capture_output=True, text=True)
            if r.returncode != 0:
                continue
            parts = []
            for name in ("init.h", "func.c", "driver.c"):
                p = Path(td) / name
                if p.exists():
                    parts.append(p.read_text())
            src = "\n".join(parts)
            if not src.strip() or not _compiles(src, clang):
                continue
            (out / f"prog_{pid:05d}.c").write_text(src)
            manifest.append({"id": pid, "family": "yarpgen", "seed": k})
            pid += 1
    return pid


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/corpus"))
    ap.add_argument("--n-per-family", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clang", default="clang-17")
    ap.add_argument("--yarpgen", default=None, help="Path to yarpgen binary")
    ap.add_argument("--n-yarpgen", type=int, default=0)
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    manifest: list[dict] = []
    pid = 0
    for family in FAMILIES:
        gen = GENERATORS[family]
        made = 0
        attempt = 0
        while made < args.n_per_family and attempt < args.n_per_family * 5:
            rng = random.Random((args.seed << 20) ^ (hash(family) & 0xffff) ^ attempt)
            random.seed(rng.random())  # for _wrap default args
            src = gen(rng)
            attempt += 1
            if not _compiles(src, args.clang):
                continue
            (args.out / f"prog_{pid:05d}.c").write_text(src)
            manifest.append({"id": pid, "family": family,
                             "seed": (args.seed, family, attempt)})
            pid += 1
            made += 1
        print(f"{family}: {made} programs")

    if args.yarpgen and args.n_yarpgen > 0:
        before = pid
        pid = run_yarpgen(args.yarpgen, args.n_yarpgen, args.out, manifest, pid,
                          args.clang)
        print(f"yarpgen: {pid - before} programs")

    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nTotal: {pid} programs -> {args.out}")


if __name__ == "__main__":
    main()
