#!/usr/bin/env python3
"""System benchmarks: latency, scalability, model size, memory.

Measures (all on CPU; report device in output):
  - compilation latency (C -> -O0 IR), with 95% CI
  - graph-construction latency vs graph size
  - encoder inference latency vs graph size (nodes)
  - encoder throughput (graphs/s) over the corpus
  - scalability with dataset size (epoch time vs #graphs)
  - model size (#params, MB) and peak memory (RSS)
  - LLVM -O baseline: IR instruction counts at -O0/-O1/-O2/-O3 (reproducible)

Outputs JSON + a scalability figure.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.optimizer.passes import compile_c_to_ir, apply_standard_opt, count_ir_instructions
from src.graph.ir_graph import IRGraphBuilder
from src.graph.graph_dataset import ir_graph_to_pyg
from src.encoder_v2.gnn_encoder import GraphGPSEncoder, EncoderConfig
from torch_geometric.data import Batch


def ci95(xs: list[float]) -> tuple[float, float]:
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    m = statistics.mean(xs)
    half = 1.96 * statistics.stdev(xs) / (len(xs) ** 0.5)
    return (m, half)


def bench_compile(progs: list[str], clang: str, reps: int = 3) -> dict:
    times = []
    with tempfile.TemporaryDirectory() as td:
        for p in progs:
            for _ in range(reps):
                t0 = time.time()
                compile_c_to_ir(p, os.path.join(td, "o.ll"), "-O0", clang)
                times.append(time.time() - t0)
    m, h = ci95(times)
    return {"mean_s": m, "ci95_s": h, "n": len(times)}


def llvm_baseline(progs: list[str], clang: str) -> dict:
    """Reproducible LLVM -O baseline: IR instruction counts per -O level."""
    levels = ["-O0", "-O1", "-O2", "-O3"]
    counts = {lv: [] for lv in levels}
    with tempfile.TemporaryDirectory() as td:
        for p in progs:
            base = os.path.join(td, "b.ll")
            if not compile_c_to_ir(p, base, "-O0", clang):
                continue
            counts["-O0"].append(count_ir_instructions(base))
            for lv in levels[1:]:
                out = os.path.join(td, f"{lv}.ll")
                if apply_standard_opt(p, out, lv, clang):
                    counts[lv].append(count_ir_instructions(out))
    summary = {}
    for lv in levels:
        if counts[lv]:
            summary[lv] = {"mean_insns": statistics.mean(counts[lv]),
                           "median_insns": statistics.median(counts[lv]),
                           "n": len(counts[lv])}
    if counts["-O0"] and counts["-O2"]:
        base_mean = statistics.mean(counts["-O0"])
        o2_mean = statistics.mean(counts["-O2"])
        summary["O0_to_O2_reduction_pct"] = 100 * (1 - o2_mean / base_mean)
    return summary


def build_graphs(progs: list[str], clang: str):
    """Return list of (pyg_data, n_nodes, build_time_s)."""
    out = []
    builder = IRGraphBuilder()
    with tempfile.TemporaryDirectory() as td:
        for p in progs:
            ir = os.path.join(td, "o.ll")
            if not compile_c_to_ir(p, ir, "-O0", clang):
                continue
            ir_text = Path(ir).read_text()
            t0 = time.time()
            g = builder.build(ir_text)
            data = ir_graph_to_pyg(g)
            bt = time.time() - t0
            out.append((data, data.num_nodes, bt))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clang", default="clang-17")
    ap.add_argument("--corpus", default="data/corpus")
    ap.add_argument("--n-programs", type=int, default=60)
    ap.add_argument("--dataset", default="data/graphs/dataset.pt")
    ap.add_argument("--output", default="runs/benchmark/metrics.json")
    ap.add_argument("--figures-dir", default="docs/figures")
    args = ap.parse_args()

    progs = sorted(glob.glob(os.path.join(args.corpus, "*.c")))[: args.n_programs]
    device = torch.device("cpu")
    enc = GraphGPSEncoder(EncoderConfig(num_layers=4)).eval()
    n_params = sum(p.numel() for p in enc.parameters())

    print("compile latency..."); compile_b = bench_compile(progs[:30], args.clang)
    print("LLVM -O baseline..."); baseline = llvm_baseline(progs, args.clang)
    print("graph construction..."); graphs = build_graphs(progs, args.clang)

    sizes = np.array([n for _, n, _ in graphs])
    build_times = np.array([t for _, _, t in graphs])

    # inference latency per graph (warm)
    infer_times = []
    with torch.no_grad():
        for data, _, _ in graphs:
            b = Batch.from_data_list([data]).to(device)
            enc(b)  # warm
            t0 = time.time()
            enc(b)
            infer_times.append(time.time() - t0)
    infer_times = np.array(infer_times)

    # throughput
    n_graphs = len(graphs)
    total_infer = float(infer_times.sum())
    throughput = n_graphs / total_infer if total_infer > 0 else float("nan")

    # scalability with dataset size: epoch time vs subset size
    from src.training.data import GraphCorpus
    full = list(torch.load(args.dataset, weights_only=False))
    scal = []
    for frac in (0.25, 0.5, 1.0):
        sub = full[: max(2, int(frac * len(full)))]
        corpus = GraphCorpus(sub)
        t0 = time.time()
        with torch.no_grad():
            for batch, _, _ in corpus.iter_batches(32, seed=0, shuffle=False):
                enc(batch.to(device))
        scal.append({"n_graphs": len(sub), "epoch_pass_s": time.time() - t0})

    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB->MB on Linux

    # correlations / scaling fits
    def linfit(x, y):
        if len(x) < 2:
            return [float("nan"), float("nan")]
        return list(np.polyfit(x, y, 1))

    metrics = {
        "device": str(device),
        "model": {"num_parameters": n_params, "size_mb": n_params * 4 / 1e6,
                  "num_layers": 4},
        "compile_latency": compile_b,
        "llvm_O_baseline": baseline,
        "graph_construction": {
            "mean_s": float(build_times.mean()),
            "vs_size_slope_s_per_node": linfit(sizes, build_times)[0],
            "n": len(graphs),
        },
        "inference_latency": {
            "mean_s": float(infer_times.mean()),
            "median_s": float(np.median(infer_times)),
            "p95_s": float(np.percentile(infer_times, 95)),
            "vs_size_slope_s_per_node": linfit(sizes, infer_times)[0],
            "min_nodes": int(sizes.min()), "max_nodes": int(sizes.max()),
        },
        "throughput_graphs_per_s": throughput,
        "scalability_dataset": scal,
        "peak_rss_mb": peak_rss_mb,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # scalability + latency figure
    figs = Path(args.figures_dir); figs.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    order = np.argsort(sizes)
    axes[0].scatter(sizes, infer_times * 1e3, s=12, alpha=0.6, label="inference")
    axes[0].scatter(sizes, build_times * 1e3, s=12, alpha=0.6, label="graph build")
    axes[0].set_xlabel("graph size (#nodes)"); axes[0].set_ylabel("latency (ms)")
    axes[0].set_title("Latency vs graph size"); axes[0].legend(); axes[0].grid(alpha=0.3)
    ds_n = [s["n_graphs"] for s in scal]; ds_t = [s["epoch_pass_s"] for s in scal]
    axes[1].plot(ds_n, ds_t, marker="o")
    axes[1].set_xlabel("dataset size (#graphs)"); axes[1].set_ylabel("full-pass time (s)")
    axes[1].set_title("Scalability with dataset size"); axes[1].grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(figs / "scalability.png", dpi=150); plt.close()
    print(f"Saved figure {figs}/scalability.png")


if __name__ == "__main__":
    main()
