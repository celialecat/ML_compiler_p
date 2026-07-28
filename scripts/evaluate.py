#!/usr/bin/env python3
"""Evaluate a trained encoder and render representation-quality figures.

Produces:
  - runs/<run>/eval.json                : numeric representation metrics
  - docs/figures/training_curves.png    : train/val loss curves
  - docs/figures/latent_pca.png         : PCA of z_sem (color=family) & z_opt (color=-O)
  - docs/figures/latent_tsne.png        : t-SNE of z_sem (color=family)
  - docs/figures/latent_umap.png        : UMAP of z_sem (color=family) [if umap available]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.training import Config
from src.training.data import GraphCorpus, make_splits
from src.training.evaluate import (
    evaluate_representation, extract_embeddings, load_family_map)
from src.encoder_v2.gnn_encoder import GraphGPSEncoder


def plot_training_curves(run_dir: Path, out: Path) -> None:
    import csv
    hist = run_dir / "history.csv"
    if not hist.exists():
        return
    epochs, tr, va, vae = [], [], [], []
    with open(hist) as f:
        for r in csv.DictReader(f):
            epochs.append(int(r["epoch"]))
            tr.append(float(r["train_loss"]))
            if r.get("val_loss"):
                va.append(float(r["val_loss"]))
                vae.append(int(r["epoch"]))
    plt.figure(figsize=(7, 4.5))
    plt.plot(epochs, tr, label="train loss", lw=2)
    if va:
        plt.plot(vae, va, label="val loss", lw=2, marker="o", ms=3)
    plt.xlabel("epoch"); plt.ylabel("JEPA loss"); plt.legend()
    plt.title("JEPA training / validation loss")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out / "training_curves.png", dpi=150); plt.close()


def _scatter(ax, xy, labels, title, names=None):
    labs = np.array(labels)
    for u in np.unique(labs):
        m = labs == u
        lbl = names[u] if names else str(u)
        ax.scatter(xy[m, 0], xy[m, 1], s=8, alpha=0.6, label=lbl)
    ax.set_title(title); ax.legend(fontsize=6, markerscale=2, ncol=2)
    ax.set_xticks([]); ax.set_yticks([])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, default="runs/full")
    ap.add_argument("--ckpt", type=str, default="checkpoints/best.pt")
    ap.add_argument("--figures-dir", type=str, default="docs/figures")
    args = ap.parse_args()

    run_dir = Path(args.run)
    cfg = Config.from_yaml(run_dir / "config.yaml")
    device = torch.device("cpu")

    enc = GraphGPSEncoder(cfg.model.to_encoder_config())
    enc.load_state_dict(torch.load(run_dir / args.ckpt, map_location="cpu"))
    enc.eval()

    splits = make_splits(cfg.data.dataset_path, cfg.data.train_frac,
                         cfg.data.val_frac, cfg.data.test_frac, cfg.data.split_seed)
    train_c, test_c = GraphCorpus(splits["train"]), GraphCorpus(splits["test"])

    metrics = evaluate_representation(enc, train_c, test_c, device)
    (run_dir / "eval.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    figs = Path(args.figures_dir); figs.mkdir(parents=True, exist_ok=True)
    plot_training_curves(run_dir, figs)

    # embeddings on the full corpus (train+val+test) for visualization
    fam_map = load_family_map("data/corpus/manifest.json")
    all_c = GraphCorpus(splits["train"] + splits["val"] + splits["test"])
    emb = extract_embeddings(enc, all_c, device, fam_map)
    inv_fam = {v: k for k, v in emb["fam_to_id"].items()}
    fam_names = [inv_fam[i] for i in range(len(inv_fam))]
    opt_names = ["-O0", "-O1", "-O2", "-O3"]

    # PCA: z_sem colored by family, z_opt colored by -O level
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    pca_sem = PCA(n_components=2).fit_transform(emb["z_sem"])
    _scatter(axes[0], pca_sem, emb["family"], "PCA(z_sem) — color = program family",
             names=fam_names)
    pca_opt = PCA(n_components=2).fit_transform(emb["z_opt"])
    _scatter(axes[1], pca_opt, emb["opt_level"], "PCA(z_opt) — color = -O level",
             names=opt_names)
    plt.tight_layout(); plt.savefig(figs / "latent_pca.png", dpi=150); plt.close()

    # t-SNE of z_sem colored by family
    n = len(emb["z_sem"])
    tsne = TSNE(n_components=2, init="pca", perplexity=min(30, max(5, n // 20)),
                random_state=0)
    xy = tsne.fit_transform(emb["z_sem"])
    fig, ax = plt.subplots(figsize=(7, 6))
    _scatter(ax, xy, emb["family"], "t-SNE(z_sem) — color = program family",
             names=fam_names)
    plt.tight_layout(); plt.savefig(figs / "latent_tsne.png", dpi=150); plt.close()

    try:
        import umap
        xy = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(
            emb["z_sem"])
        fig, ax = plt.subplots(figsize=(7, 6))
        _scatter(ax, xy, emb["family"], "UMAP(z_sem) — color = program family",
                 names=fam_names)
        plt.tight_layout(); plt.savefig(figs / "latent_umap.png", dpi=150); plt.close()
    except Exception as e:
        print(f"[umap] skipped: {e}")

    print(f"Figures written to {figs}/")


if __name__ == "__main__":
    main()
