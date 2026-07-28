"""Auxiliary prediction tasks for multi-task JEPA training.

These tasks provide additional supervision signals that improve
representation quality by forcing the encoder to capture specific
aspects of program behavior.

Implemented tasks:
1. PassPredictor: predict which optimization passes were applied
2. SpeedupEstimator: predict expected speedup vs. -O0
3. OptLevelClassifier: classify optimization level (0/1/2/3)
4. InstructionCountPredictor: predict relative instruction count reduction
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class PassPredictor(nn.Module):
    """Predict which LLVM optimization passes were applied.

    Multi-label binary classification: for each pass in the vocabulary,
    predict whether it was applied to produce this IR.

    This forces z_opt to capture fine-grained optimization information
    beyond just the -O level.

    Args:
        input_dim: Input embedding dimension (z_opt dim).
        num_passes: Number of passes in the vocabulary.
        hidden_dim: Hidden layer dimension.
    """

    def __init__(
        self,
        input_dim: int = 32,
        num_passes: int = 50,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_passes),
        )

    def forward(self, z_opt: torch.Tensor) -> torch.Tensor:
        """Predict pass application probabilities.

        Args:
            z_opt: [B, input_dim] optimization embedding

        Returns:
            [B, num_passes] logits (apply sigmoid for probabilities)
        """
        return self.net(z_opt)

    def loss(self, z_opt: torch.Tensor, pass_labels: torch.Tensor) -> torch.Tensor:
        """Compute multi-label BCE loss.

        Args:
            z_opt: [B, input_dim]
            pass_labels: [B, num_passes] binary labels

        Returns:
            Scalar loss
        """
        logits = self.forward(z_opt)
        return F.binary_cross_entropy_with_logits(logits, pass_labels.float())


class SpeedupEstimator(nn.Module):
    """Predict runtime speedup relative to -O0.

    Regression task: given the full embedding z, predict the
    expected speedup factor (e.g., 2.5x faster than -O0).

    This validates that the representation captures performance-
    relevant information.

    Args:
        input_dim: Full embedding dimension (z_sem + z_opt + z_mem).
        hidden_dim: Hidden layer dimension.
    """

    def __init__(self, input_dim: int = 144, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),  # Speedup is always positive
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Predict speedup factor.

        Args:
            z: [B, input_dim] full program embedding

        Returns:
            [B, 1] predicted speedup (>= 0)
        """
        return self.net(z)

    def loss(self, z: torch.Tensor, speedup_targets: torch.Tensor) -> torch.Tensor:
        """Smooth L1 loss on predicted speedup.

        Args:
            z: [B, input_dim]
            speedup_targets: [B, 1] or [B] measured speedup values

        Returns:
            Scalar loss
        """
        pred = self.forward(z)
        target = speedup_targets.view(-1, 1)
        return F.smooth_l1_loss(pred, target)


class OptLevelClassifier(nn.Module):
    """Classify optimization level from z_opt.

    Simple diagnostic task: if z_opt correctly captures optimization
    information, it should linearly separate optimization levels.

    Used primarily for evaluation (probing), not training.

    Args:
        input_dim: z_opt dimension.
        num_levels: Number of optimization levels (typically 4: O0-O3).
    """

    def __init__(self, input_dim: int = 32, num_levels: int = 4):
        super().__init__()
        self.classifier = nn.Linear(input_dim, num_levels)

    def forward(self, z_opt: torch.Tensor) -> torch.Tensor:
        """Classify optimization level.

        Args:
            z_opt: [B, input_dim]

        Returns:
            [B, num_levels] logits
        """
        return self.classifier(z_opt)

    def loss(self, z_opt: torch.Tensor, level_labels: torch.Tensor) -> torch.Tensor:
        """Cross-entropy loss for opt level classification."""
        logits = self.forward(z_opt)
        return F.cross_entropy(logits, level_labels)


class InstructionCountPredictor(nn.Module):
    """Predict relative instruction count reduction.

    Predicts the ratio: (IR_size_optimized / IR_size_O0) which
    indicates how much the optimizer reduced the program.

    This ratio is in [0, 1] (optimized is always <= original size).

    Args:
        input_dim: Full embedding dimension.
        hidden_dim: Hidden layer dimension.
    """

    def __init__(self, input_dim: int = 144, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),  # Output in [0, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Predict instruction count ratio.

        Args:
            z: [B, input_dim]

        Returns:
            [B, 1] predicted ratio (optimized_size / original_size)
        """
        return self.net(z)

    def loss(self, z: torch.Tensor, ratio_targets: torch.Tensor) -> torch.Tensor:
        """MSE loss on predicted size ratio."""
        pred = self.forward(z)
        target = ratio_targets.view(-1, 1)
        return F.mse_loss(pred, target)


class AuxiliaryTaskHead(nn.Module):
    """Combined auxiliary task module.

    Manages all auxiliary tasks and computes their weighted sum.
    Each task can be enabled/disabled and weighted independently.

    Args:
        z_dim: Full latent dimension.
        z_opt_dim: Optimization sub-embedding dimension.
        num_passes: Number of optimization passes to predict.
        task_weights: Dict mapping task name to loss weight.
    """

    def __init__(
        self,
        z_dim: int = 144,
        z_opt_dim: int = 32,
        num_passes: int = 50,
        task_weights: Optional[dict[str, float]] = None,
    ):
        super().__init__()
        self.pass_predictor = PassPredictor(z_opt_dim, num_passes)
        self.speedup_estimator = SpeedupEstimator(z_dim)
        self.opt_classifier = OptLevelClassifier(z_opt_dim)
        self.size_predictor = InstructionCountPredictor(z_dim)

        self.weights = task_weights or {
            "pass_prediction": 1.0,
            "speedup": 0.5,
            "opt_level": 0.5,
            "size_reduction": 0.5,
        }

    def forward(
        self,
        z: torch.Tensor,
        z_opt: torch.Tensor,
        targets: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Compute all auxiliary task losses.

        Args:
            z: [B, z_dim] full embedding
            z_opt: [B, z_opt_dim] optimization sub-embedding
            targets: Dict with task-specific target tensors:
                - 'pass_labels': [B, num_passes] binary
                - 'speedup': [B] or [B, 1]
                - 'opt_level': [B] integer labels
                - 'size_ratio': [B] or [B, 1]

        Returns:
            Dict with per-task losses and total 'aux_loss'
        """
        losses = {}
        total = torch.tensor(0.0, device=z.device)

        if "pass_labels" in targets:
            l = self.pass_predictor.loss(z_opt, targets["pass_labels"])
            losses["pass_loss"] = l
            total = total + self.weights.get("pass_prediction", 1.0) * l

        if "speedup" in targets:
            l = self.speedup_estimator.loss(z, targets["speedup"])
            losses["speedup_loss"] = l
            total = total + self.weights.get("speedup", 0.5) * l

        if "opt_level" in targets:
            l = self.opt_classifier.loss(z_opt, targets["opt_level"])
            losses["opt_level_loss"] = l
            total = total + self.weights.get("opt_level", 0.5) * l

        if "size_ratio" in targets:
            l = self.size_predictor.loss(z, targets["size_ratio"])
            losses["size_loss"] = l
            total = total + self.weights.get("size_reduction", 0.5) * l

        losses["aux_loss"] = total
        return losses
