#!/usr/bin/env python3
"""Train the GraphGPS/JEPA encoder on the program-graph corpus.

Usage:
    python scripts/train.py                          # defaults (full model)
    python scripts/train.py --config configs/full.yaml
    python scripts/train.py --epochs 60 --out runs/full
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training import Config, JEPATrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config) if args.config else Config()
    if args.dataset:
        cfg.data.dataset_path = args.dataset
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.out:
        cfg.train.out_dir = args.out
    if args.seed is not None:
        cfg.train.seed = args.seed
    if args.device:
        cfg.train.device = args.device

    JEPATrainer(cfg).train()


if __name__ == "__main__":
    main()
