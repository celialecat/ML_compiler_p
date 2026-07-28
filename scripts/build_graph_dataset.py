#!/usr/bin/env python3
"""Build a PyTorch Geometric dataset from C source files.

Compiles each C file at multiple optimization levels, builds program
graphs, converts to PyG Data objects, and saves as a .pt dataset file.

Usage:
    python scripts/build_graph_dataset.py --source-dir tests/programs/ --output-dir data/graphs/
    python scripts/build_graph_dataset.py --ir-dir /path/to/ll/files --output-dir data/graphs/

The resulting dataset can be loaded with:
    data_list = torch.load('data/graphs/dataset.pt')
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.graph import build_graph_from_ir, ir_graph_to_pyg, EdgeType


OPT_LEVELS = ["-O0", "-O1", "-O2", "-O3"]


def compile_to_ir(source_path: Path, opt_level: str, clang: str = "clang-17") -> str:
    """Compile a C file to LLVM IR text at the given optimization level."""
    result = subprocess.run(
        [clang, "-S", "-emit-llvm", opt_level, str(source_path), "-o", "-"],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Compilation failed for {source_path} {opt_level}: {result.stderr}")
    return result.stdout


def process_source_file(
    source_path: Path,
    opt_levels: list[str],
    clang: str,
    program_id: int,
) -> list[dict]:
    """Process one C source file at multiple optimization levels.

    Returns a list of dicts with 'data', 'program_id', 'opt_level', etc.
    """
    results = []
    for opt in opt_levels:
        try:
            ir_text = compile_to_ir(source_path, opt, clang)
            graph = build_graph_from_ir(ir_text)
            data = ir_graph_to_pyg(graph)

            # Store metadata
            data.program_id = torch.tensor([program_id], dtype=torch.long)
            data.opt_level = torch.tensor([opt_levels.index(opt)], dtype=torch.long)
            data.num_data_edges = torch.tensor(
                [graph.num_edges_by_type(EdgeType.DATA)], dtype=torch.long
            )
            data.num_control_edges = torch.tensor(
                [graph.num_edges_by_type(EdgeType.CONTROL)], dtype=torch.long
            )
            data.num_call_edges = torch.tensor(
                [graph.num_edges_by_type(EdgeType.CALL)], dtype=torch.long
            )

            results.append({
                "data": data,
                "source": source_path.name,
                "opt_level": opt,
                "num_nodes": graph.num_nodes,
                "num_edges": graph.num_edges,
            })
        except Exception as e:
            print(f"  WARNING: Failed {source_path.name} {opt}: {e}")

    return results


def build_dataset(
    source_dir: Path,
    output_dir: Path,
    opt_levels: list[str],
    clang: str,
) -> None:
    """Build the full dataset from a directory of C source files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all C source files
    source_files = sorted(source_dir.glob("*.c"))
    if not source_files:
        print(f"No .c files found in {source_dir}")
        return

    print(f"Found {len(source_files)} source files")
    print(f"Optimization levels: {opt_levels}")
    print(f"Expected graphs: {len(source_files) * len(opt_levels)}")
    print()

    all_data = []
    stats = {"total": 0, "failed": 0}

    for prog_id, source_path in enumerate(source_files):
        print(f"[{prog_id + 1}/{len(source_files)}] {source_path.name}")
        results = process_source_file(source_path, opt_levels, clang, prog_id)

        for r in results:
            all_data.append(r["data"])
            stats["total"] += 1
            print(f"    {r['opt_level']}: {r['num_nodes']} nodes, {r['num_edges']} edges")

    # Save dataset
    dataset_path = output_dir / "dataset.pt"
    torch.save(all_data, dataset_path)
    print(f"\nDataset saved to {dataset_path}")
    print(f"  Total graphs: {stats['total']}")
    print(f"  Failed: {stats['failed']}")

    # Save individual graphs as well
    individual_dir = output_dir / "individual"
    individual_dir.mkdir(exist_ok=True)
    for i, data in enumerate(all_data):
        torch.save(data, individual_dir / f"graph_{i:04d}.pt")
    print(f"  Individual graphs saved to {individual_dir}/")


def build_from_ir_dir(ir_dir: Path, output_dir: Path) -> None:
    """Build dataset from pre-compiled .ll files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    ll_files = sorted(ir_dir.glob("*.ll"))
    if not ll_files:
        print(f"No .ll files found in {ir_dir}")
        return

    print(f"Found {len(ll_files)} IR files")

    all_data = []
    for i, ll_path in enumerate(ll_files):
        try:
            ir_text = ll_path.read_text()
            graph = build_graph_from_ir(ir_text)
            data = ir_graph_to_pyg(graph)
            data.program_id = torch.tensor([i], dtype=torch.long)
            all_data.append(data)
            print(f"  [{i+1}] {ll_path.name}: {graph.num_nodes} nodes, {graph.num_edges} edges")
        except Exception as e:
            print(f"  [{i+1}] FAILED {ll_path.name}: {e}")

    dataset_path = output_dir / "dataset.pt"
    torch.save(all_data, dataset_path)
    print(f"\nSaved {len(all_data)} graphs to {dataset_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build graph dataset from C/IR files")
    parser.add_argument("--source-dir", type=Path, help="Directory of .c source files")
    parser.add_argument("--ir-dir", type=Path, help="Directory of .ll IR files")
    parser.add_argument("--output-dir", type=Path, default=Path("data/graphs"),
                        help="Output directory for dataset")
    parser.add_argument("--opt-levels", nargs="+", default=OPT_LEVELS,
                        help="Optimization levels to compile at")
    parser.add_argument("--clang", default="clang-17", help="Clang binary path")

    args = parser.parse_args()

    if args.ir_dir:
        build_from_ir_dir(args.ir_dir, args.output_dir)
    elif args.source_dir:
        build_dataset(args.source_dir, args.output_dir, args.opt_levels, args.clang)
    else:
        # Default: use test programs
        source_dir = Path(__file__).parent.parent / "tests" / "programs"
        build_dataset(source_dir, args.output_dir, args.opt_levels, args.clang)


if __name__ == "__main__":
    main()
