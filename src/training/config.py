"""Typed, serializable configuration for JEPA encoder training.

A single :class:`Config` dataclass groups four sub-configs (data / model / loss
/ train). It round-trips to YAML so every run is fully described and
reproducible by a single file. Ablations are expressed by toggling fields on
:class:`ModelConfig` / :class:`LossConfig`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

from src.encoder_v2.gnn_encoder import EncoderConfig


@dataclass
class DataConfig:
    dataset_path: str = "data/graphs/dataset.pt"
    train_frac: float = 0.7
    val_frac: float = 0.15
    test_frac: float = 0.15
    split_seed: int = 0  # split is by program id -> no leakage across -O views


@dataclass
class ModelConfig:
    num_layers: int = 4
    num_heads: int = 4
    node_emb_dim: int = 128
    dropout: float = 0.1
    z_sem_dim: int = 96
    z_opt_dim: int = 32
    z_mem_dim: int = 16
    use_global_attention: bool = True
    use_local_gnn: bool = True

    def to_encoder_config(self) -> EncoderConfig:
        return EncoderConfig(
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            node_emb_dim=self.node_emb_dim,
            dropout=self.dropout,
            z_sem_dim=self.z_sem_dim,
            z_opt_dim=self.z_opt_dim,
            z_mem_dim=self.z_mem_dim,
            use_global_attention=self.use_global_attention,
            use_local_gnn=self.use_local_gnn,
        )


@dataclass
class LossConfig:
    inv_weight: float = 25.0
    var_weight: float = 25.0
    cov_weight: float = 1.0
    repulsion_margin: float = 1.0
    repulsion_weight: float = 10.0
    cross_cov_weight: float = 5.0
    use_repulsion: bool = True
    use_factorization: bool = True
    use_disentanglement: bool = True


@dataclass
class TrainConfig:
    epochs: int = 60
    programs_per_batch: int = 32      # B programs; each contributes its -O views
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "cpu"
    out_dir: str = "runs/full"
    tensorboard: bool = True
    log_every: int = 20
    eval_every: int = 5


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_yaml(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        with open(path) as f:
            raw: dict[str, Any] = yaml.safe_load(f)
        return cls(
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**raw.get("model", {})),
            loss=LossConfig(**raw.get("loss", {})),
            train=TrainConfig(**raw.get("train", {})),
        )
