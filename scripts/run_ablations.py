#!/usr/bin/env python3
"""Train and evaluate ablation variants of the encoder/objective.

Each variant toggles exactly one design choice relative to the full model, so
the contribution of every component is isolated. All variants share the same
data splits, seed, and epoch budget for a fair comparison. Results are written
to ``runs/ablations/summary.{json,csv}``.

Variants:
  full              : complete model (GraphGPS + factorized JEPA + repulsion +
                      disentanglement)
  no_repulsion      : remove inter-centroid repulsion
  no_disentangle    : remove cross-covariance disentanglement
  no_factorization  : z_opt no longer has its own invariance target
  vicreg_only       : invariance + variance + covariance only (no repulsion,
                      no disentanglement)
  no_attention      : local GIN only (no global self-attention) == "no GraphGPS"
  no_local_gnn      : global attention only (no GIN message passing)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.training import Config, JEPATrainer
from src.training.data import GraphCorpus, make_splits
from src.training.evaluate import evaluate_representation
from src.encoder_v2.gnn_encoder import GraphGPSEncoder


def variant_config(name: str, epochs: int, dataset: str) -> Config:
    cfg = Config()
    cfg.train.epochs = epochs
    cfg.data.dataset_path = dataset
    cfg.train.out_dir = f"runs/ablations/{name}"
    cfg.train.tensorboard = False
    cfg.train.log_every = max(epochs // 2, 1)

    if name == "full":
        pass
    elif name == "no_repulsion":
        cfg.loss.use_repulsion = False
    elif name == "no_disentangle":
        cfg.loss.use_disentanglement = False
    elif name == "no_factorization":
        cfg.loss.use_factorization = False
    elif name == "vicreg_only":
        cfg.loss.use_repulsion = False
        cfg.loss.use_disentanglement = False
    elif name == "no_attention":
        cfg.model.use_global_attention = False
    elif name == "no_local_gnn":
        cfg.model.use_local_gnn = False
    else:
        raise ValueError(name)
    return cfg


VARIANTS = ["full", "no_repulsion", "no_disentangle", "no_factorization",
            "vicreg_only", "no_attention", "no_local_gnn"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--dataset", type=str, default="data/graphs/dataset.pt")
    ap.add_argument("--variants", nargs="+", default=VARIANTS)
    args = ap.parse_args()

    device = torch.device("cpu")
    rows = []
    for name in args.variants:
        print(f"\n===== ABLATION: {name} =====", flush=True)
        cfg = variant_config(name, args.epochs, args.dataset)
        trainer = JEPATrainer(cfg)
        summary = trainer.train()

        # reload best checkpoint and evaluate representation quality
        enc = GraphGPSEncoder(cfg.model.to_encoder_config())
        ckpt = Path(cfg.train.out_dir) / "checkpoints" / "best.pt"
        if ckpt.exists():
            enc.load_state_dict(torch.load(ckpt, map_location="cpu"))
        splits = make_splits(cfg.data.dataset_path, cfg.data.train_frac,
                             cfg.data.val_frac, cfg.data.test_frac,
                             cfg.data.split_seed)
        metrics = evaluate_representation(
            enc, GraphCorpus(splits["train"]), GraphCorpus(splits["test"]), device)
        row = {"variant": name, "best_val_loss": summary["best_val_loss"],
               "num_parameters": summary["num_parameters"]}
        row.update(metrics)
        rows.append(row)
        print(f"[{name}] fam<-zsem={metrics.get('probe_family_from_zsem'):.3f} "
              f"opt<-zopt={metrics.get('probe_optlevel_from_zopt'):.3f} "
              f"opt<-zsem={metrics.get('probe_optlevel_from_zsem'):.3f}", flush=True)

    out = Path("runs/ablations")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(rows, indent=2))
    if rows:
        fields = sorted({k for r in rows for k in r})
        fields = ["variant"] + [f for f in fields if f != "variant"]
        with open(out / "summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    print(f"\nWrote {out}/summary.json")


if __name__ == "__main__":
    main()
