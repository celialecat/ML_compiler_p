"""Cross-attention predictor for JEPA.

Instead of a simple MLP predictor, uses cross-attention between
context tokens and target position queries. This allows the predictor
to selectively attend to relevant parts of the context graph when
predicting masked regions.

Architecture:
    Context embeddings → K, V
    Target position queries → Q
    Cross-Attention → predicted target representations

Advantages over MLP predictor:
- Can handle variable-length contexts
- Learns which context nodes are relevant for each prediction
- Better captures structural relationships
- More expressive than fixed-size bottleneck
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossAttentionPredictor(nn.Module):
    """Cross-attention based predictor for JEPA.

    Given context node embeddings (from visible graph regions) and
    target position encodings (for masked regions), predicts the
    latent representations of the masked targets.

    Args:
        hidden_dim: Dimension of context/target representations.
        num_heads: Number of attention heads.
        num_layers: Number of cross-attention layers.
        dropout: Dropout rate.
        output_dim: Output dimension (target latent dim). If None, same as hidden_dim.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.1,
        output_dim: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or hidden_dim
        self.num_layers = num_layers

        # Learnable target queries (position-conditioned)
        self.target_proj = nn.Linear(hidden_dim, hidden_dim)

        # Cross-attention layers
        self.cross_attn_layers = nn.ModuleList([
            CrossAttentionBlock(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.output_dim),
        )

    def forward(
        self,
        context: torch.Tensor,
        target_pos: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict target representations from context.

        Args:
            context: [B, N_ctx, D] context node embeddings
            target_pos: [B, N_tgt, D] target position encodings
            context_mask: [B, N_ctx] bool mask (True = valid)

        Returns:
            [B, N_tgt, output_dim] predicted target representations
        """
        # Project target positions into query space
        queries = self.target_proj(target_pos)

        # Cross-attention: queries attend to context
        for layer in self.cross_attn_layers:
            queries = layer(queries, context, context_mask)

        # Project to output space
        return self.output_proj(queries)


class CrossAttentionBlock(nn.Module):
    """Single cross-attention block with FFN."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Cross-attention + FFN with residual connections.

        Args:
            query: [B, N_q, D]
            context: [B, N_kv, D]
            context_mask: [B, N_kv] bool (True = valid key)
        """
        # Cross-attention
        key_padding_mask = None
        if context_mask is not None:
            # MultiheadAttention expects True = IGNORE
            key_padding_mask = ~context_mask

        attn_out, _ = self.cross_attn(
            query, context, context,
            key_padding_mask=key_padding_mask,
        )
        query = self.norm1(query + attn_out)

        # FFN
        query = self.norm2(query + self.ffn(query))
        return query


class GraphPredictor(nn.Module):
    """Graph-conditioned predictor.

    Uses the full graph structure of the context (not just pooled
    embeddings) to make predictions about masked targets.
    Operates at the graph level: predicts z_target from z_context.

    This is simpler than the node-level CrossAttentionPredictor
    and is used when predicting graph-level properties.
    """

    def __init__(
        self,
        input_dim: int = 144,
        hidden_dim: int = 256,
        output_dim: int = 144,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        layers = []
        dim = input_dim
        for i in range(num_layers - 1):
            layers.extend([
                nn.Linear(dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            dim = hidden_dim
        layers.append(nn.Linear(dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z_context: torch.Tensor) -> torch.Tensor:
        """Predict target embedding from context embedding.

        Args:
            z_context: [B, input_dim] context graph embedding

        Returns:
            [B, output_dim] predicted target embedding
        """
        return self.net(z_context)
