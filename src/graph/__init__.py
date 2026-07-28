"""Graph-based LLVM IR representation module.

Transforms LLVM IR into a data-flow / control-flow graph suitable for
Graph Neural Networks, following ProgramML-like principles.
"""

from .ir_graph import (
    IRGraph, IRNode, IREdge, EdgeType, NodeCategory,
    build_graph_from_ir, build_graph_from_file,
)
from .graph_dataset import ir_graph_to_pyg, IRGraphDataset, build_dataset_from_graphs
from .graph_visualization import visualize_graph

__all__ = [
    "IRGraph", "IRNode", "IREdge", "EdgeType", "NodeCategory",
    "build_graph_from_ir", "build_graph_from_file",
    "ir_graph_to_pyg", "IRGraphDataset", "build_dataset_from_graphs",
    "visualize_graph",
]
