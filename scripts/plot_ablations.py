#!/usr/bin/env python3
"""Render the ablation summary as a grouped bar chart.

Reads ``runs/ablations/summary.csv`` and writes ``docs/figures/ablations.png``.
Each variant shows the family linear-probe accuracy (from z_sem) and the
z_sem-by-family clustering ARI, the two metrics most affected by the objective
design choices.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ORDER = ["full", "no_repulsion", "no_disentangle", "no_factorization",
         "vicreg_only", "no_attention", "no_local_gnn"]
LABELS = {
    "full": "full",
    "no_repulsion": "− repulsion",
    "no_disentangle": "− disentangle",
    "no_factorization": "− factorization",
    "vicreg_only": "VICReg-only",
    "no_attention": "− attention",
    "no_local_gnn": "− local GNN",
}


def main() -> None:
    rows = {r["variant"]: r for r in csv.DictReader(
        open("runs/ablations/summary.csv"))}
    variants = [v for v in ORDER if v in rows]
    fam = [float(rows[v]["probe_family_from_zsem"]) for v in variants]
    ari = [float(rows[v]["ari_zsem_family"]) for v in variants]

    x = np.arange(len(variants))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10, 5))
    b1 = ax.bar(x - w / 2, fam, w, label="family probe (z_sem)", color="#3b76af")
    b2 = ax.bar(x + w / 2, ari, w, label="clustering ARI (z_sem)", color="#ef8636")
    ax.axhline(1 / 6, ls="--", c="gray", lw=1, label="family chance (1/6)")
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[v] for v in variants], rotation=20, ha="right")
    ax.set_ylabel("score")
    ax.set_ylim(-0.1, 1.0)
    ax.set_title("Ablation study: contribution of each design choice\n"
                 "(held-out test programs; 60-epoch budget, shared seed)")
    ax.legend(loc="upper right", fontsize=9)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom" if h >= 0 else "top",
                        fontsize=7)
    fig.tight_layout()
    out = Path("docs/figures/ablations.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
