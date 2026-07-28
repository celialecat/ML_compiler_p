"""Cost model: predicts relative performance from IR features.

This is the supervised cost model (improvement P2 from the JEPA-COMPILER roadmap):
given IR features, predict whether the code is "unoptimized" or "optimized"
and estimate the relative speedup.

Currently uses a simple logistic regression on IR features. Can be replaced
with a neural network operating on z_speed embeddings when the full
JEPA encoder is integrated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .ir_features import IRFeatures


@dataclass
class CostPrediction:
    """Predicted optimization level and relative cost."""
    opt_level_score: float   # 0.0 = looks like -O0, 1.0 = looks like -O3
    predicted_label: str     # "unoptimized" or "optimized"
    feature_importance: dict[str, float]


class SimpleCostModel:
    """Logistic regression cost model trained on IR feature differences.

    Features that indicate optimization:
      - Fewer alloca (mem2reg promotes to registers)
      - Fewer basic blocks (simplifycfg merges)
      - More phi nodes (SSA from mem2reg)
      - Fewer loads/stores (register promotion)
      - Fewer total instructions (DCE, instcombine)
    """

    # Hand-tuned weights (sign indicates direction of optimization).
    # Negative = fewer is more optimized, Positive = more is more optimized.
    WEIGHTS = {
        "n_instructions": -0.01,
        "n_basic_blocks": -0.05,
        "n_phi_nodes": 0.10,
        "n_allocs": -0.20,
        "n_loads": -0.08,
        "n_stores": -0.12,
        "n_geps": -0.03,
        "n_binary_ops": -0.005,
        "n_branches": -0.04,
        "avg_bb_size": 0.02,
    }
    BIAS = 0.3

    def predict(self, features: IRFeatures) -> CostPrediction:
        """Predict optimization level from IR features."""
        feature_values = {
            "n_instructions": features.n_instructions,
            "n_basic_blocks": features.n_basic_blocks,
            "n_phi_nodes": features.n_phi_nodes,
            "n_allocs": features.n_allocs,
            "n_loads": features.n_loads,
            "n_stores": features.n_stores,
            "n_geps": features.n_geps,
            "n_binary_ops": features.n_binary_ops,
            "n_branches": features.n_branches,
            "avg_bb_size": features.avg_bb_size,
        }
        score = self.BIAS
        importances = {}
        for name, weight in self.WEIGHTS.items():
            val = feature_values[name]
            contribution = weight * float(val)
            score += contribution
            importances[name] = contribution

        # Sigmoid to [0, 1]
        opt_score = 1.0 / (1.0 + np.exp(-score))
        label = "optimized" if opt_score > 0.5 else "unoptimized"

        return CostPrediction(
            opt_level_score=float(opt_score),
            predicted_label=label,
            feature_importance=importances,
        )

    def compare(self, features_before: IRFeatures,
                features_after: IRFeatures) -> dict:
        """Compare two IR versions and predict which is more optimized."""
        pred_before = self.predict(features_before)
        pred_after = self.predict(features_after)

        return {
            "before_score": pred_before.opt_level_score,
            "after_score": pred_after.opt_level_score,
            "improvement": pred_after.opt_level_score - pred_before.opt_level_score,
            "before_label": pred_before.predicted_label,
            "after_label": pred_after.predicted_label,
            "instruction_reduction": (
                features_before.n_instructions - features_after.n_instructions
            ),
        }
