"""GraphGPS-based program encoder.

Architecture: GPS (General, Powerful, Scalable) Graph Transformer
that combines:
1. Local message passing (GIN - Graph Isomorphism Network) for
   expressive structural encoding within neighborhoods.
2. Global self-attention for long-range dependencies across the
   program graph.
3. Positional/structural encodings (random walk, degree-based).

This follows the GPS recipe from Rampasek et al. (NeurIPS 2022)
adapted for heterogeneous compiler graphs with typed nodes/edges.

References:
- GPS: Rampasek et al., "Recipe for a General, Powerful, Scalable
  Graph Transformer" (NeurIPS 2022)
- GIN: Xu et al., "How Powerful are Graph Neural Networks?" (ICLR 2019)
- ProGraML: Cummins et al., "ProGraML: A Graph-based Program
  Representation" (ICML 2021)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import (
    GINEConv,
    global_mean_pool,
    global_max_pool,
)
from torch_geometric.utils import to_dense_batch


@dataclass
class EncoderConfig:
    """Configuration for the GraphGPS program encoder."""
    # Vocabulary sizes
    num_opcodes: int = 64
    num_types: int = 18
    num_categories: int = 3
    num_edge_types: int = 3

    # Embedding dimensions
    node_emb_dim: int = 128
    edge_emb_dim: int = 32

    # GPS layers
    num_layers: int = 6
    num_heads: int = 4
    dropout: float = 0.1
    attn_dropout: float = 0.1

    # Positional encoding
    pe_dim: int = 16        # Random walk PE dimension
    use_degree_pe: bool = True

    # Architecture ablation switches (all True => full GraphGPS)
    use_global_attention: bool = True   # global self-attention branch
    use_local_gnn: bool = True          # local GIN message-passing branch

    # Output dimensions (factorized latent space)
    z_sem_dim: int = 96      # Semantic embedding
    z_opt_dim: int = 32      # Optimization profile
    z_mem_dim: int = 16      # Memory behavior
    # Total: z_sem + z_opt + z_mem = 144

    @property
    def hidden_dim(self) -> int:
        return self.node_emb_dim

    @property
    def total_z_dim(self) -> int:
        return self.z_sem_dim + self.z_opt_dim + self.z_mem_dim


class NodeEmbedding(nn.Module):
    """Embed node features (opcode, type, category) into continuous space."""

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.opcode_emb = nn.Embedding(cfg.num_opcodes, cfg.node_emb_dim)
        self.type_emb = nn.Embedding(cfg.num_types, cfg.node_emb_dim)
        self.category_emb = nn.Embedding(cfg.num_categories, cfg.node_emb_dim)
        # Learned combination weights
        self.combine = nn.Linear(cfg.node_emb_dim * 3, cfg.node_emb_dim)
        self.norm = nn.LayerNorm(cfg.node_emb_dim)

    def forward(self, opcode_id: torch.Tensor, type_id: torch.Tensor,
                category: torch.Tensor) -> torch.Tensor:
        """Embed discrete node features.

        Args:
            opcode_id: [N] tensor of opcode vocabulary IDs
            type_id: [N] tensor of type vocabulary IDs
            category: [N] tensor of node categories

        Returns:
            [N, hidden_dim] continuous node embeddings
        """
        h_op = self.opcode_emb(opcode_id)
        h_ty = self.type_emb(type_id)
        h_cat = self.category_emb(category)
        h = torch.cat([h_op, h_ty, h_cat], dim=-1)
        return self.norm(self.combine(h))


class PositionalEncoding(nn.Module):
    """Structural positional encoding for graph nodes.

    Combines:
    1. Log-degree per edge type (structural PE from JEPA-COMPILER)
    2. Random walk structural encoding (RWSE)
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        # Degree-based PE: log(1 + degree) for each edge type
        degree_input = cfg.num_edge_types * 2 if cfg.use_degree_pe else 0
        self.use_degree = cfg.use_degree_pe
        self.num_edge_types = cfg.num_edge_types

        if degree_input > 0:
            self.degree_proj = nn.Linear(degree_input, cfg.pe_dim)

        # RWSE: random walk landing probabilities (precomputed)
        self.rwse_proj = nn.Linear(cfg.pe_dim, cfg.pe_dim)

        total_pe = cfg.pe_dim * (2 if cfg.use_degree_pe else 1)
        self.output_proj = nn.Linear(total_pe, cfg.node_emb_dim)

    def forward(self, data: Data, h: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to node embeddings.

        Args:
            data: PyG Data object with edge_index and edge_type
            h: [N, hidden_dim] current node embeddings

        Returns:
            [N, hidden_dim] embeddings with positional information added
        """
        pe_parts = []
        N = h.size(0)

        if self.use_degree:
            # Compute in-degree and out-degree per edge type
            degrees = torch.zeros(N, self.num_edge_types * 2,
                                  device=h.device)
            if data.edge_index.numel() > 0:
                edge_type = data.edge_type if hasattr(data, 'edge_type') else \
                    data.edge_attr[:, 0].long()
                for et in range(self.num_edge_types):
                    mask = edge_type == et
                    if mask.any():
                        # In-degree
                        dst = data.edge_index[1, mask]
                        degrees[:, et].scatter_add_(0, dst, torch.ones_like(dst, dtype=torch.float))
                        # Out-degree
                        src = data.edge_index[0, mask]
                        degrees[:, self.num_edge_types + et].scatter_add_(
                            0, src, torch.ones_like(src, dtype=torch.float)
                        )
            # Log-transform
            degrees = torch.log1p(degrees)
            pe_parts.append(self.degree_proj(degrees))

        # Simple RWSE approximation: use node degree as proxy
        # (Full RWSE requires precomputation; here we use a lightweight version)
        node_degree = torch.zeros(N, device=h.device)
        if data.edge_index.numel() > 0:
            node_degree.scatter_add_(
                0, data.edge_index[1],
                torch.ones(data.edge_index.size(1), device=h.device)
            )
        # Encode degree info as a simple PE
        rwse_feat = torch.zeros(N, self.rwse_proj.in_features, device=h.device)
        rwse_feat[:, 0] = torch.log1p(node_degree)
        pe_parts.append(self.rwse_proj(rwse_feat))

        pe = torch.cat(pe_parts, dim=-1)
        return h + self.output_proj(pe)


class GINLayer(nn.Module):
    """GIN (Graph Isomorphism Network) layer with edge features.

    GIN is maximally expressive among 1-WL GNNs, making it ideal for
    distinguishing structurally similar programs (e.g., O1 vs O2).
    """

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1):
        super().__init__()
        mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.conv = GINEConv(mlp, edge_dim=edge_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor) -> torch.Tensor:
        """GIN message passing with residual connection."""
        out = self.conv(x, edge_index, edge_attr)
        return self.norm(x + self.dropout(out))


class GlobalAttentionLayer(nn.Module):
    """Multi-head self-attention over all nodes (global context).

    Captures long-range dependencies that local message passing misses,
    such as inter-procedural data flow or distant loop dependencies.
    """

    def __init__(self, hidden_dim: int, num_heads: int,
                 dropout: float = 0.1, attn_dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        assert hidden_dim % num_heads == 0

        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(attn_dropout)

    def forward(self, x: torch.Tensor, batch: Optional[torch.Tensor] = None
                ) -> torch.Tensor:
        """Global self-attention with batch support.

        Args:
            x: [N, hidden_dim] node features
            batch: [N] batch assignment vector (for batched graphs)

        Returns:
            [N, hidden_dim] attention-updated features
        """
        # Convert to dense batch for efficient attention
        if batch is not None:
            x_dense, mask = to_dense_batch(x, batch)
            # x_dense: [B, max_nodes, hidden_dim]
        else:
            x_dense = x.unsqueeze(0)
            mask = torch.ones(1, x.size(0), dtype=torch.bool, device=x.device)

        B, L, D = x_dense.shape
        qkv = self.qkv(x_dense).reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, L, d]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        scale = math.sqrt(self.head_dim)
        attn = torch.matmul(q, k.transpose(-2, -1)) / scale

        # Mask padding
        if mask is not None:
            attn_mask = mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
            attn = attn.masked_fill(~attn_mask, float('-inf'))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # [B, H, L, d]
        out = out.transpose(1, 2).reshape(B, L, D)
        out = self.out_proj(out)

        # Extract back to sparse format
        if batch is not None:
            out = out[mask]
        else:
            out = out.squeeze(0)

        return self.norm(x + self.dropout(out))


class GPSLayer(nn.Module):
    """Single GPS layer: local GIN + global attention + FFN.

    Follows the GPS recipe:
    h = GIN(h, edges) + Attention(h) + FFN(h)
    with residual connections and layer norms.
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        self.use_local_gnn = cfg.use_local_gnn
        self.use_global_attention = cfg.use_global_attention
        self.local_gnn = (
            GINLayer(cfg.hidden_dim, cfg.edge_emb_dim, cfg.dropout)
            if cfg.use_local_gnn else None
        )
        self.global_attn = (
            GlobalAttentionLayer(
                cfg.hidden_dim, cfg.num_heads, cfg.dropout, cfg.attn_dropout)
            if cfg.use_global_attention else None
        )
        self.ffn = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim * 4, cfg.hidden_dim),
            nn.Dropout(cfg.dropout),
        )
        self.ffn_norm = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor,
                batch: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Local message passing
        if self.local_gnn is not None:
            x = self.local_gnn(x, edge_index, edge_attr)
        # Global attention
        if self.global_attn is not None:
            x = self.global_attn(x, batch)
        # Feed-forward
        x = self.ffn_norm(x + self.ffn(x))
        return x


class GraphGPSEncoder(nn.Module):
    """Full GraphGPS encoder for LLVM IR programs.

    Architecture:
        Input: PyG Data (opcode_id, type_id, category, edge_index, edge_type)
        -> Node embedding (opcode + type + category)
        -> Positional encoding (degree PE + RWSE)
        -> N x GPS layers (GIN local + global attention + FFN)
        -> Graph-level pooling (mean || max)
        -> Factorized projection heads (z_sem, z_opt, z_mem)

    Output: factorized latent z = [z_sem | z_opt | z_mem]
    """

    def __init__(self, cfg: Optional[EncoderConfig] = None):
        super().__init__()
        if cfg is None:
            cfg = EncoderConfig()
        self.cfg = cfg

        # Input embeddings
        self.node_emb = NodeEmbedding(cfg)
        self.edge_emb = nn.Embedding(cfg.num_edge_types, cfg.edge_emb_dim)
        self.pos_enc = PositionalEncoding(cfg)

        # GPS layers
        self.layers = nn.ModuleList([
            GPSLayer(cfg) for _ in range(cfg.num_layers)
        ])

        # Graph-level readout: mean || max pooling
        pooled_dim = cfg.hidden_dim * 2

        # Factorized projection heads
        self.proj_sem = nn.Sequential(
            nn.Linear(pooled_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.z_sem_dim),
        )
        self.proj_opt = nn.Sequential(
            nn.Linear(pooled_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.z_opt_dim),
        )
        self.proj_mem = nn.Sequential(
            nn.Linear(pooled_dim, cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.z_mem_dim),
        )

    def forward(self, data: Data) -> dict[str, torch.Tensor]:
        """Encode a program graph into factorized latent representations.

        Args:
            data: PyG Data with opcode_id, type_id, node_type, edge_index,
                  edge_type (or edge_attr), and optional batch vector.

        Returns:
            Dict with keys:
                'z': [B, total_z_dim] full concatenated embedding
                'z_sem': [B, z_sem_dim] semantic embedding
                'z_opt': [B, z_opt_dim] optimization profile
                'z_mem': [B, z_mem_dim] memory behavior
                'node_h': [N, hidden_dim] per-node representations
        """
        # Extract features
        opcode_id = data.opcode_id.clamp(0, self.cfg.num_opcodes - 1)
        type_id = data.type_id.clamp(0, self.cfg.num_types - 1)
        category = data.node_type.clamp(0, self.cfg.num_categories - 1)

        # Node embedding
        h = self.node_emb(opcode_id, type_id, category)

        # Positional encoding
        h = self.pos_enc(data, h)

        # Edge features
        if hasattr(data, 'edge_type') and data.edge_type.numel() > 0:
            edge_type = data.edge_type.clamp(0, self.cfg.num_edge_types - 1)
        elif data.edge_attr is not None and data.edge_attr.numel() > 0:
            edge_type = data.edge_attr[:, 0].long().clamp(0, self.cfg.num_edge_types - 1)
        else:
            edge_type = torch.zeros(data.edge_index.size(1), dtype=torch.long,
                                    device=h.device)
        edge_attr = self.edge_emb(edge_type)

        # GPS layers
        batch = data.batch if hasattr(data, 'batch') and data.batch is not None else None
        for layer in self.layers:
            h = layer(h, data.edge_index, edge_attr, batch)

        node_h = h  # Save per-node representations

        # Graph-level pooling
        if batch is None:
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)

        h_mean = global_mean_pool(h, batch)
        h_max = global_max_pool(h, batch)
        h_graph = torch.cat([h_mean, h_max], dim=-1)

        # Factorized projections
        z_sem = self.proj_sem(h_graph)
        z_opt = self.proj_opt(h_graph)
        z_mem = self.proj_mem(h_graph)
        z = torch.cat([z_sem, z_opt, z_mem], dim=-1)

        return {
            "z": z,
            "z_sem": z_sem,
            "z_opt": z_opt,
            "z_mem": z_mem,
            "node_h": node_h,
        }


class ProgramEncoder(nn.Module):
    """High-level wrapper: LLVM IR -> latent representation.

    Convenience class that combines graph construction and GNN encoding
    for end-to-end use in the optimization pipeline.
    """

    def __init__(self, cfg: Optional[EncoderConfig] = None):
        super().__init__()
        self.encoder = GraphGPSEncoder(cfg)
        self.cfg = self.encoder.cfg

    def forward(self, data: Data) -> dict[str, torch.Tensor]:
        """Encode PyG Data into latent space."""
        return self.encoder(data)

    @property
    def output_dim(self) -> int:
        return self.cfg.total_z_dim
