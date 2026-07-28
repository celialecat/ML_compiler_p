"""JEPA training loop with checkpointing, logging and validation.

Implements a full, reproducible training procedure for the GraphGPS encoder
under the :class:`FactorizedJEPALoss`. Produces:

- ``config.yaml``         : exact configuration used
- ``history.csv``         : per-epoch train/val losses and components
- ``checkpoints/best.pt`` : weights at lowest validation loss
- ``checkpoints/last.pt`` : final weights
- ``metrics.json``        : summary (best epoch, final losses, model size)
- TensorBoard event files (optional)
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import torch

from src.encoder_v2.gnn_encoder import GraphGPSEncoder
from src.encoder_v2.jepa_objective import FactorizedJEPALoss
from .config import Config
from .data import GraphCorpus, make_splits
from .seed import set_seed


class JEPATrainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        set_seed(cfg.train.seed)
        self.device = torch.device(cfg.train.device)

        splits = make_splits(
            cfg.data.dataset_path, cfg.data.train_frac,
            cfg.data.val_frac, cfg.data.test_frac, cfg.data.split_seed,
        )
        self.train_corpus = GraphCorpus(splits["train"])
        self.val_corpus = GraphCorpus(splits["val"])
        self.test_corpus = GraphCorpus(splits["test"])

        self.encoder = GraphGPSEncoder(cfg.model.to_encoder_config()).to(self.device)
        self.loss_fn = FactorizedJEPALoss(
            inv_weight=cfg.loss.inv_weight,
            var_weight=cfg.loss.var_weight,
            cov_weight=cfg.loss.cov_weight,
            repulsion_margin=cfg.loss.repulsion_margin,
            repulsion_weight=cfg.loss.repulsion_weight,
            cross_cov_weight=cfg.loss.cross_cov_weight,
            use_repulsion=cfg.loss.use_repulsion,
            use_factorization=cfg.loss.use_factorization,
            use_disentanglement=cfg.loss.use_disentanglement,
        ).to(self.device)

        self.opt = torch.optim.AdamW(
            self.encoder.parameters(), lr=cfg.train.lr,
            weight_decay=cfg.train.weight_decay,
        )
        self.out_dir = Path(cfg.train.out_dir)
        (self.out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        cfg.to_yaml(self.out_dir / "config.yaml")

        self.writer = None
        if cfg.train.tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.writer = SummaryWriter(str(self.out_dir / "tb"))
            except Exception as e:  # tensorboard optional
                print(f"[trainer] TensorBoard disabled: {e}")

    # -- learning-rate schedule: linear warmup then cosine decay --
    def _lr_scale(self, epoch: int) -> float:
        w = self.cfg.train.warmup_epochs
        T = self.cfg.train.epochs
        if epoch < w:
            return (epoch + 1) / max(w, 1)
        progress = (epoch - w) / max(T - w, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    def _run_epoch(self, corpus: GraphCorpus, epoch: int, train: bool) -> dict:
        self.encoder.train(train)
        totals: dict[str, float] = {}
        n_batches = 0
        seed = self.cfg.train.seed * 100003 + epoch
        for batch, prog_ids, opt_ids in corpus.iter_batches(
            self.cfg.train.programs_per_batch, seed, shuffle=train
        ):
            batch = batch.to(self.device)
            prog_ids = prog_ids.to(self.device)
            opt_ids = opt_ids.to(self.device)
            with torch.set_grad_enabled(train):
                out = self.encoder(batch)
                losses = self.loss_fn(
                    out["z_sem"], out["z_opt"], out["z_mem"], prog_ids, opt_ids
                )
                loss = losses["loss"]
            if train:
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.encoder.parameters(), self.cfg.train.grad_clip
                )
                self.opt.step()
            for k, v in losses.items():
                totals[k] = totals.get(k, 0.0) + float(v.detach())
            n_batches += 1
        return {k: v / max(n_batches, 1) for k, v in totals.items()}

    def train(self) -> dict:
        cfg = self.cfg.train
        base_lr = cfg.lr
        history_path = self.out_dir / "history.csv"
        best_val = float("inf")
        best_epoch = -1
        fields = None
        t0 = time.time()

        with open(history_path, "w", newline="") as fcsv:
            writer = None
            for epoch in range(cfg.epochs):
                scale = self._lr_scale(epoch)
                for g in self.opt.param_groups:
                    g["lr"] = base_lr * scale

                tr = self._run_epoch(self.train_corpus, epoch, train=True)
                row = {"epoch": epoch, "lr": base_lr * scale}
                row.update({f"train_{k}": v for k, v in tr.items()})

                if epoch % cfg.eval_every == 0 or epoch == cfg.epochs - 1:
                    va = self._run_epoch(self.val_corpus, epoch, train=False)
                    row.update({f"val_{k}": v for k, v in va.items()})
                    if va["loss"] < best_val:
                        best_val = va["loss"]
                        best_epoch = epoch
                        torch.save(self.encoder.state_dict(),
                                   self.out_dir / "checkpoints" / "best.pt")

                if fields is None:
                    fields = list(row.keys())
                    writer = csv.DictWriter(fcsv, fieldnames=fields)
                    writer.writeheader()
                writer.writerow({k: row.get(k, "") for k in fields})
                fcsv.flush()

                if self.writer is not None:
                    for k, v in row.items():
                        if k != "epoch":
                            self.writer.add_scalar(k.replace("_", "/", 1), v, epoch)

                if epoch % cfg.log_every == 0 or epoch == cfg.epochs - 1:
                    msg = f"epoch {epoch:3d} | train_loss {tr['loss']:.4f}"
                    if "val_loss" in row:
                        msg += f" | val_loss {row['val_loss']:.4f}"
                    print(msg, flush=True)

        torch.save(self.encoder.state_dict(),
                   self.out_dir / "checkpoints" / "last.pt")

        n_params = sum(p.numel() for p in self.encoder.parameters())
        summary = {
            "best_val_loss": best_val,
            "best_epoch": best_epoch,
            "epochs": cfg.epochs,
            "num_parameters": n_params,
            "model_size_mb": n_params * 4 / 1e6,
            "train_programs": self.train_corpus.num_programs,
            "val_programs": self.val_corpus.num_programs,
            "test_programs": self.test_corpus.num_programs,
            "train_seconds": time.time() - t0,
            "device": str(self.device),
        }
        (self.out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
        if self.writer is not None:
            self.writer.close()
        print(f"[trainer] done. best val {best_val:.4f} @ epoch {best_epoch}; "
              f"{n_params/1e6:.2f}M params; {summary['train_seconds']:.1f}s")
        return summary
