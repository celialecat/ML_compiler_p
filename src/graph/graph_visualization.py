"""Graph visualization using NetworkX and Matplotlib.

Provides debugging-oriented visualization of IR graphs, showing
nodes colored by type and edges colored by edge type.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import networkx as nx

from .ir_graph import IRGraph, EdgeType, NodeCategory


# Color schemes
_NODE_COLORS = {
    NodeCategory.INSTRUCTION: "#58a6ff",  # blue
    NodeCategory.CONSTANT: "#f0883e",     # orange
    NodeCategory.ARGUMENT: "#3fb950",     # green
}

_EDGE_COLORS = {
    EdgeType.DATA: "#8b949e",      # gray
    EdgeType.CONTROL: "#f85149",   # red
    EdgeType.CALL: "#d2a8ff",      # purple
}

_EDGE_STYLES = {
    EdgeType.DATA: "solid",
    EdgeType.CONTROL: "dashed",
    EdgeType.CALL: "dotted",
}


def ir_graph_to_networkx(graph: IRGraph) -> nx.DiGraph:
    """Convert an IRGraph to a NetworkX DiGraph for visualization."""
    G = nx.DiGraph()

    for node in graph.nodes:
        label = node.ssa_name if node.ssa_name else node.opcode
        if node.category == NodeCategory.CONSTANT:
            label = node.text[:15]
        G.add_node(
            node.node_id,
            label=label,
            category=node.category,
            opcode=node.opcode,
            bb_id=node.bb_id,
            function_id=node.function_id,
        )

    for edge in graph.edges:
        G.add_edge(
            edge.src, edge.dst,
            edge_type=edge.edge_type,
        )

    return G


def visualize_graph(
    graph: IRGraph,
    title: str = "IR Program Graph",
    save_path: Optional[str] = None,
    figsize: tuple[int, int] = (16, 12),
    show_labels: bool = True,
    max_nodes: int = 100,
) -> None:
    """Visualize an IR graph with colored nodes and edges.

    Args:
        graph: The IRGraph to visualize.
        title: Plot title.
        save_path: If provided, save figure to this path instead of showing.
        figsize: Figure size in inches.
        show_labels: Whether to show node labels.
        max_nodes: Maximum nodes to display (truncates large graphs).
    """
    if graph.num_nodes > max_nodes:
        print(f"Warning: graph has {graph.num_nodes} nodes, showing first {max_nodes}")

    G = ir_graph_to_networkx(graph)

    # Truncate if too large
    if len(G) > max_nodes:
        nodes_to_keep = list(G.nodes())[:max_nodes]
        G = G.subgraph(nodes_to_keep).copy()

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Layout
    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        pos = nx.spring_layout(G, k=2.0, iterations=50, seed=42)

    # Draw nodes by category
    for cat, color in _NODE_COLORS.items():
        node_list = [n for n, d in G.nodes(data=True) if d.get("category") == cat]
        if node_list:
            nx.draw_networkx_nodes(
                G, pos, nodelist=node_list, node_color=color,
                node_size=300, alpha=0.8, ax=ax,
            )

    # Draw edges by type
    for etype, color in _EDGE_COLORS.items():
        edge_list = [(u, v) for u, v, d in G.edges(data=True)
                     if d.get("edge_type") == etype]
        if edge_list:
            nx.draw_networkx_edges(
                G, pos, edgelist=edge_list, edge_color=color,
                style=_EDGE_STYLES[etype], alpha=0.6,
                arrows=True, arrowsize=10, ax=ax,
            )

    # Labels
    if show_labels:
        labels = {n: d.get("label", str(n)) for n, d in G.nodes(data=True)}
        nx.draw_networkx_labels(
            G, pos, labels, font_size=6, font_color="white", ax=ax,
        )

    # Legend
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Patch(facecolor=_NODE_COLORS[NodeCategory.INSTRUCTION], label="Instruction"),
        Patch(facecolor=_NODE_COLORS[NodeCategory.CONSTANT], label="Constant"),
        Patch(facecolor=_NODE_COLORS[NodeCategory.ARGUMENT], label="Argument"),
        Line2D([0], [0], color=_EDGE_COLORS[EdgeType.DATA], label="Data flow"),
        Line2D([0], [0], color=_EDGE_COLORS[EdgeType.CONTROL],
               linestyle="dashed", label="Control flow"),
        Line2D([0], [0], color=_EDGE_COLORS[EdgeType.CALL],
               linestyle="dotted", label="Call"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=8)

    ax.set_title(title, fontsize=12)
    ax.set_facecolor("#0d1117")
    fig.set_facecolor("#0d1117")
    ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="#0d1117")
        plt.close()
    else:
        plt.show()
