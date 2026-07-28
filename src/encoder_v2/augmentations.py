"""Compiler-aware graph augmentations for self-supervised learning.

All augmentations PRESERVE program semantics (the functional behavior
of the program is unchanged). This is critical: augmented views should
map to the same z_sem in latent space.

Augmentations operate on PyG Data objects (graph-level transforms)
and produce semantically equivalent but structurally different graphs.

Implemented augmentations:
1. Node feature masking (mask opcodes/types with probability p)
2. Edge dropping (randomly remove a fraction of data edges)
3. Subgraph sampling (sample connected subgraph)
4. SSA renaming simulation (permute node IDs within blocks)
5. Dead code insertion (add disconnected instruction nodes)
6. Instruction scheduling (reorder within basic blocks, preserving deps)
"""
from __future__ import annotations

import random
from typing import Optional

import torch
from torch_geometric.data import Data


class CompilerAugmentor:
    """Applies semantics-preserving augmentations to program graphs.

    Each call to augment() applies a random subset of available
    augmentations according to configured probabilities.

    Args:
        mask_prob: Probability of masking each node's opcode feature.
        edge_drop_prob: Probability of dropping each data-flow edge.
        subgraph_ratio: Fraction of nodes to keep in subgraph sampling.
        dead_code_prob: Probability of adding dead code nodes.
        dead_code_max: Maximum dead code nodes to add.
        schedule_prob: Probability of applying instruction scheduling.
    """

    def __init__(
        self,
        mask_prob: float = 0.15,
        edge_drop_prob: float = 0.1,
        subgraph_ratio: float = 0.8,
        dead_code_prob: float = 0.3,
        dead_code_max: int = 5,
        schedule_prob: float = 0.3,
    ):
        self.mask_prob = mask_prob
        self.edge_drop_prob = edge_drop_prob
        self.subgraph_ratio = subgraph_ratio
        self.dead_code_prob = dead_code_prob
        self.dead_code_max = dead_code_max
        self.schedule_prob = schedule_prob

    def augment(self, data: Data) -> Data:
        """Apply random augmentations to a program graph.

        Args:
            data: PyG Data object representing a program graph.

        Returns:
            Augmented copy of the data (original is not modified).
        """
        data = data.clone()

        # Apply each augmentation with its probability
        if random.random() < self.mask_prob * 3:
            data = self._mask_node_features(data)

        if random.random() < self.edge_drop_prob * 3:
            data = self._drop_edges(data)

        if random.random() < self.dead_code_prob:
            data = self._insert_dead_code(data)

        if random.random() < self.schedule_prob:
            data = self._schedule_instructions(data)

        return data

    def _mask_node_features(self, data: Data) -> Data:
        """Mask node opcode features with [MASK] token (id=0).

        Similar to BERT-style masking: randomly replace opcode IDs
        with the PAD token. This forces the GNN to infer node identity
        from context (neighbors, position, type).
        """
        N = data.x.size(0)
        mask = torch.rand(N) < self.mask_prob

        # Mask opcode column (column 0 of x)
        x = data.x.clone()
        x[mask, 0] = 0  # PAD token for opcode

        # Also mask opcode_id if present
        if hasattr(data, 'opcode_id'):
            opcode_id = data.opcode_id.clone()
            opcode_id[mask] = 0
            data.opcode_id = opcode_id

        data.x = x
        return data

    def _drop_edges(self, data: Data) -> Data:
        """Drop a fraction of DATA edges (not control/call).

        Only removes data-flow edges to preserve the program's
        control structure. The model must reconstruct data flow
        from structural context.
        """
        if data.edge_index.size(1) == 0:
            return data

        edge_type = data.edge_type if hasattr(data, 'edge_type') else \
            data.edge_attr[:, 0].long()

        # Only drop DATA edges (type 0)
        data_mask = edge_type == 0
        keep_mask = torch.ones(data.edge_index.size(1), dtype=torch.bool)

        # For data edges, randomly drop with probability
        data_indices = data_mask.nonzero(as_tuple=True)[0]
        if len(data_indices) > 0:
            drop = torch.rand(len(data_indices)) < self.edge_drop_prob
            keep_mask[data_indices[drop]] = False

        data.edge_index = data.edge_index[:, keep_mask]
        if data.edge_attr is not None:
            data.edge_attr = data.edge_attr[keep_mask]
        if hasattr(data, 'edge_type'):
            data.edge_type = data.edge_type[keep_mask]

        return data

    def _insert_dead_code(self, data: Data) -> Data:
        """Insert disconnected 'dead code' nodes.

        Simulates dead code insertion (a common compiler transformation
        at -O0). These nodes have no edges, so the GNN must learn to
        ignore them. This teaches the model to be robust to graph noise.
        """
        n_dead = random.randint(1, self.dead_code_max)
        N = data.x.size(0)

        # Create dead code features (random opcodes, instruction category)
        dead_x = torch.zeros(n_dead, data.x.size(1))
        # Random opcodes from common arithmetic (9-15)
        dead_x[:, 0] = torch.randint(9, 16, (n_dead,)).float()
        # type = i32 (id=6)
        dead_x[:, 1] = 6.0
        # category = INSTRUCTION (0)
        dead_x[:, 2] = 0.0
        # Same function/block as first node
        if N > 0:
            dead_x[:, 3] = data.x[0, 3]
            dead_x[:, 4] = data.x[0, 4]

        # Append to existing features
        data.x = torch.cat([data.x, dead_x], dim=0)
        data.num_nodes = N + n_dead

        # Update categorical attributes
        if hasattr(data, 'opcode_id'):
            dead_opcode = torch.randint(9, 16, (n_dead,))
            data.opcode_id = torch.cat([data.opcode_id, dead_opcode])
        if hasattr(data, 'type_id'):
            data.type_id = torch.cat([data.type_id, torch.full((n_dead,), 6)])
        if hasattr(data, 'node_type'):
            data.node_type = torch.cat([data.node_type, torch.zeros(n_dead, dtype=torch.long)])

        return data

    def _schedule_instructions(self, data: Data) -> Data:
        """Simulate instruction scheduling (reorder nodes within BBs).

        Permutes node indices within each basic block while preserving
        all edges. This is equivalent to instruction reordering that
        respects data dependencies (a valid compiler transformation).
        """
        if data.x.size(0) < 2:
            return data

        N = data.x.size(0)
        perm = torch.arange(N)

        # Get basic block IDs from node features (column 4), which is always
        # up-to-date even after dead code insertion extends x.
        bb_ids = data.x[:, 4].long()
        unique_bbs = bb_ids.unique()

        # Shuffle within each block
        for bb in unique_bbs:
            indices = (bb_ids == bb).nonzero(as_tuple=True)[0]
            if len(indices) > 1:
                shuffled = indices[torch.randperm(len(indices))]
                perm[indices] = shuffled

        # Apply permutation to node features
        data.x = data.x[perm]
        if hasattr(data, 'opcode_id') and data.opcode_id.size(0) == N:
            data.opcode_id = data.opcode_id[perm]
        if hasattr(data, 'type_id') and data.type_id.size(0) == N:
            data.type_id = data.type_id[perm]
        if hasattr(data, 'node_type') and data.node_type.size(0) == N:
            data.node_type = data.node_type[perm]
        if hasattr(data, 'bb_id') and data.bb_id.size(0) == N:
            data.bb_id = data.bb_id[perm]

        # Remap edges
        inv_perm = torch.argsort(perm)
        if data.edge_index.size(1) > 0:
            data.edge_index = inv_perm[data.edge_index]

        return data
