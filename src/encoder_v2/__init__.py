"""JEPA-v2 encoder: Graph-based program representation learning.

Implements:
- GraphGPS encoder (local GIN + global attention)
- VICReg + repulsion JEPA objective
- Factorized latent space (z_sem / z_opt / z_mem)
- Cross-attention predictor
- Compiler-aware augmentations
- Auxiliary prediction tasks
"""

from .gnn_encoder import GraphGPSEncoder, ProgramEncoder
from .jepa_objective import JEPALoss, VICRegLoss
from .predictor import CrossAttentionPredictor
from .augmentations import CompilerAugmentor
from .auxiliary_tasks import PassPredictor, SpeedupEstimator

__all__ = [
    "GraphGPSEncoder",
    "ProgramEncoder",
    "JEPALoss",
    "VICRegLoss",
    "CrossAttentionPredictor",
    "CompilerAugmentor",
    "PassPredictor",
    "SpeedupEstimator",
]
