"""Convert IRGraph to PyTorch Geometric Data objects.

Provides the bridge between the IR graph representation and PyG's
tensor-based format for use with Graph Neural Networks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from torch_geometric.data import Data, InMemoryDataset

from .ir_graph import IRGraph, EdgeType, NodeCategory


# --- Opcode vocabulary (common LLVM opcodes) ---
# This covers the vast majority of opcodes encountered in real LLVM IR.
# Unknown opcodes map to <UNK> (id=1).
DEFAULT_OPCODE_VOCAB: dict[str, int] = {
    "<PAD>": 0, "<UNK>": 1,
    # Memory
    "alloca": 2, "load": 3, "store": 4, "getelementptr": 5,
    "fence": 6, "cmpxchg": 7, "atomicrmw": 8,
    # Binary arithmetic
    "add": 9, "sub": 10, "mul": 11, "sdiv": 12, "udiv": 13,
    "srem": 14, "urem": 15,
    # Floating-point arithmetic
    "fadd": 16, "fsub": 17, "fmul": 18, "fdiv": 19, "frem": 20,
    # Bitwise
    "shl": 21, "lshr": 22, "ashr": 23, "and": 24, "or": 25, "xor": 26,
    # Comparison
    "icmp": 27, "fcmp": 28,
    # Conversion
    "trunc": 29, "zext": 30, "sext": 31, "fptrunc": 32, "fpext": 33,
    "fptoui": 34, "fptosi": 35, "uitofp": 36, "sitofp": 37,
    "ptrtoint": 38, "inttoptr": 39, "bitcast": 40, "addrspacecast": 41,
    # Control flow
    "br": 42, "switch": 43, "ret": 44, "indirectbr": 45,
    "invoke": 46, "resume": 47, "unreachable": 48,
    # Other
    "phi": 49, "select": 50, "call": 51, "extractvalue": 52,
    "insertvalue": 53, "extractelement": 54, "insertelement": 55,
    "shufflevector": 56, "landingpad": 57, "freeze": 58,
    # Special (our additions)
    "const": 59, "arg": 60,
}

# --- Type vocabulary ---
DEFAULT_TYPE_VOCAB: dict[str, int] = {
    "<PAD>": 0, "<UNK>": 1,
    "void": 2, "i1": 3, "i8": 4, "i16": 5, "i32": 6, "i64": 7,
    "i128": 8, "float": 9, "double": 10, "ptr": 11,
    "label": 12, "token": 13, "metadata": 14,
    # Vector/aggregate types (coarsened)
    "vector": 15, "array": 16, "struct": 17,
}


def _classify_type(type_str: str) -> int:
    """Map an LLVM type string to its vocabulary ID."""
    t = type_str.strip()
    if t in DEFAULT_TYPE_VOCAB:
        return DEFAULT_TYPE_VOCAB[t]
    if t.startswith("<") and "x" in t:
        return DEFAULT_TYPE_VOCAB["vector"]
    if t.startswith("["):
        return DEFAULT_TYPE_VOCAB["array"]
    if t.startswith("{") or t.startswith("%"):
        return DEFAULT_TYPE_VOCAB["struct"]
    if t.startswith("i") and t[1:].isdigit():
        # Non-standard integer width
        return DEFAULT_TYPE_VOCAB["<UNK>"]
    return DEFAULT_TYPE_VOCAB["<UNK>"]


def ir_graph_to_pyg(
    graph: IRGraph,
    opcode_vocab: Optional[dict[str, int]] = None,
    type_vocab: Optional[dict[str, int]] = None,
) -> Data:
    """Convert an IRGraph to a PyTorch Geometric Data object.

    Node features (x): [opcode_id, type_id, node_category, function_id, bb_id]
    Edge index: [2, num_edges] in COO format.
    Edge attr: [num_edges, 1] edge type encoding.

    Additional attributes stored in Data:
        - node_type: [N] tensor of NodeCategory values
        - opcode_id: [N] tensor of opcode vocabulary IDs
        - function_id: [N] tensor of function assignments
        - bb_id: [N] tensor of basic block assignments
        - edge_type: [E] tensor of EdgeType values

    Args:
        graph: The IRGraph to convert.
        opcode_vocab: Optional custom opcode vocabulary mapping.
        type_vocab: Optional custom type vocabulary mapping.

    Returns:
        A torch_geometric.data.Data object ready for GNN consumption.
    """
    if opcode_vocab is None:
        opcode_vocab = DEFAULT_OPCODE_VOCAB
    if type_vocab is None:
        type_vocab = DEFAULT_TYPE_VOCAB

    num_nodes = graph.num_nodes
    num_edges = graph.num_edges

    # Build node feature tensors
    opcode_ids = torch.zeros(num_nodes, dtype=torch.long)
    type_ids = torch.zeros(num_nodes, dtype=torch.long)
    categories = torch.zeros(num_nodes, dtype=torch.long)
    func_ids = torch.zeros(num_nodes, dtype=torch.long)
    bb_ids = torch.zeros(num_nodes, dtype=torch.long)

    for node in graph.nodes:
        nid = node.node_id
        opcode_ids[nid] = opcode_vocab.get(node.opcode, opcode_vocab["<UNK>"])
        type_ids[nid] = _classify_type(node.llvm_type)
        categories[nid] = int(node.category)
        func_ids[nid] = node.function_id
        bb_ids[nid] = max(node.bb_id, 0)  # -1 -> 0 for constants/args

    # Node features: concatenate as integer features
    # Shape: [N, 5]
    x = torch.stack([opcode_ids, type_ids, categories, func_ids, bb_ids], dim=1).float()

    # Build edge index and edge attributes
    if num_edges > 0:
        src_list = []
        dst_list = []
        edge_types = []
        for edge in graph.edges:
            src_list.append(edge.src)
            dst_list.append(edge.dst)
            edge_types.append(int(edge.edge_type))
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(edge_types, dtype=torch.long).unsqueeze(1).float()
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 1), dtype=torch.float)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        num_nodes=num_nodes,
    )
    # Store additional typed attributes
    data.node_type = categories
    data.opcode_id = opcode_ids
    data.type_id = type_ids
    data.function_id = func_ids
    data.bb_id = bb_ids
    data.edge_type = torch.tensor(
        [int(e.edge_type) for e in graph.edges], dtype=torch.long
    ) if num_edges > 0 else torch.zeros(0, dtype=torch.long)

    return data


class IRGraphDataset(InMemoryDataset):
    """PyTorch Geometric InMemoryDataset for LLVM IR graphs.

    Stores pre-built graph .pt files and loads them into memory.

    Args:
        root: Root directory for dataset storage.
        transform: Optional transform applied after loading.
        pre_transform: Optional transform applied during processing.
    """

    def __init__(
        self,
        root: str,
        transform=None,
        pre_transform=None,
    ):
        super().__init__(root, transform, pre_transform)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self) -> list[str]:
        return []

    @property
    def processed_file_names(self) -> list[str]:
        return ["data.pt"]

    def process(self) -> None:
        """Process raw .ll files into graph Data objects.

        Expects .ll files in self.raw_dir. Override or call
        build_dataset_from_dir() to populate.
        """
        pass


def build_dataset_from_graphs(
    graphs: list[IRGraph],
    labels: Optional[list[int]] = None,
    save_path: Optional[str] = None,
) -> list[Data]:
    """Convert a list of IRGraphs to PyG Data objects.

    Args:
        graphs: List of IRGraph instances.
        labels: Optional labels (e.g., optimization level).
        save_path: If provided, save the dataset as a .pt file.

    Returns:
        List of torch_geometric.data.Data objects.
    """
    data_list = []
    for i, g in enumerate(graphs):
        data = ir_graph_to_pyg(g)
        if labels is not None:
            data.y = torch.tensor([labels[i]], dtype=torch.long)
        data_list.append(data)

    if save_path is not None:
        torch.save(data_list, save_path)

    return data_list
