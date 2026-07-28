"""LLVM IR to Graph conversion using llvmlite bindings.

Parses LLVM textual IR into a structured directed graph with three
edge types (data flow, control flow, call) following ProgramML principles.

Uses llvmlite for robust parsing of LLVM IR (functions, basic blocks,
instructions, operands, types). Falls back to textual parsing only for
information unavailable through the binding API (e.g., extracting SSA
variable names from instruction text when llvmlite doesn't expose them
as .name attributes on unnamed temporaries).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional

import llvmlite.binding as llvm


class EdgeType(IntEnum):
    """Edge type encoding for the program graph."""
    DATA = 0       # Producer -> consumer (SSA def-use chain)
    CONTROL = 1    # Basic block -> successor basic block
    CALL = 2       # Call site -> callee function entry


class NodeCategory(IntEnum):
    """Node category encoding."""
    INSTRUCTION = 0
    CONSTANT = 1
    ARGUMENT = 2


@dataclass
class IRNode:
    """A node in the IR graph.

    Attributes:
        node_id: Unique integer ID within the graph.
        category: Whether this is an instruction, constant, or argument.
        opcode: The LLVM opcode string (e.g., 'add', 'load', 'phi').
                'const' for constants, 'arg' for arguments.
        llvm_type: The LLVM type string (e.g., 'i32', 'ptr', 'void').
        function_id: Index of the function this node belongs to.
        bb_id: Index of the basic block this node belongs to.
                -1 for constants and arguments not in a block.
        text: The full textual representation of the instruction/value.
        ssa_name: The SSA variable name (e.g., '%3', '%x') if any.
    """
    node_id: int
    category: NodeCategory
    opcode: str
    llvm_type: str
    function_id: int
    bb_id: int
    text: str
    ssa_name: str = ""


@dataclass
class IREdge:
    """A directed edge in the IR graph.

    Attributes:
        src: Source node ID.
        dst: Destination node ID.
        edge_type: One of EdgeType (DATA, CONTROL, CALL).
    """
    src: int
    dst: int
    edge_type: EdgeType


@dataclass
class IRGraph:
    """Complete program graph built from LLVM IR.

    Contains nodes (instructions, constants, arguments) and edges
    (data flow, control flow, call) representing the structure of
    one LLVM module.
    """
    nodes: list[IRNode] = field(default_factory=list)
    edges: list[IREdge] = field(default_factory=list)
    functions: dict[str, int] = field(default_factory=dict)
    opcode_vocab: dict[str, int] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def num_edges_by_type(self, edge_type: EdgeType) -> int:
        """Count edges of a specific type."""
        return sum(1 for e in self.edges if e.edge_type == edge_type)

    def get_node(self, node_id: int) -> IRNode:
        """Get a node by its ID."""
        return self.nodes[node_id]

    def successors(self, node_id: int) -> list[int]:
        """Get all successor node IDs."""
        return [e.dst for e in self.edges if e.src == node_id]

    def predecessors(self, node_id: int) -> list[int]:
        """Get all predecessor node IDs."""
        return [e.src for e in self.edges if e.dst == node_id]


# --- Regex for extracting SSA names from instruction text ---
_SSA_DEF_RE = re.compile(r"^\s*(%[\w.]+)\s*=")
_SSA_USE_RE = re.compile(r"%[\w.]+")
_BB_LABEL_RE = re.compile(r"^(\d+):")


def _extract_ssa_name(inst_text: str) -> str:
    """Extract the SSA variable name defined by an instruction."""
    m = _SSA_DEF_RE.match(inst_text)
    return m.group(1) if m else ""


def _extract_bb_label_from_operand(op_str: str) -> str:
    """Extract block label from a BB operand's string representation.

    llvmlite's str(bb_operand) looks like:
      '7:                ; preds = %19, %2\\n  %8 = load ...'
    We extract '7' as the label.
    """
    m = _BB_LABEL_RE.match(op_str.strip())
    if m:
        return m.group(1)
    return ""


def _extract_arg_ssa_name(arg_text: str) -> str:
    """Extract SSA name from argument text like 'i32 noundef %0'."""
    matches = _SSA_USE_RE.findall(arg_text)
    return matches[-1] if matches else ""


class IRGraphBuilder:
    """Builds an IRGraph from LLVM textual IR using llvmlite.

    Single-pass design per function: creates nodes and data-flow edges
    as instructions are visited. Control-flow and call edges are deferred
    and resolved after the function's blocks are fully processed.
    """

    def __init__(self) -> None:
        self._graph = IRGraph()
        self._next_node_id: int = 0
        self._func_idx: int = 0
        self._bb_idx: int = 0
        self._opcode_to_id: dict[str, int] = {"<PAD>": 0, "<UNK>": 1}
        # Global: function entry nodes for call edge resolution
        self._func_entry_nodes: dict[str, int] = {}

    def build(self, ir_text: str) -> IRGraph:
        """Parse LLVM IR text and build the complete program graph."""
        try:
            module = llvm.parse_assembly(ir_text)
            module.verify()
        except Exception as e:
            raise RuntimeError(f"Failed to parse/verify LLVM IR: {e}") from e

        # Process each defined function
        for func in module.functions:
            if func.is_declaration:
                continue
            self._process_function(func)

        self._graph.opcode_vocab = dict(self._opcode_to_id)
        return self._graph

    def _get_opcode_id(self, opcode: str) -> int:
        if opcode not in self._opcode_to_id:
            self._opcode_to_id[opcode] = len(self._opcode_to_id)
        return self._opcode_to_id[opcode]

    def _add_node(self, category: NodeCategory, opcode: str,
                  llvm_type: str, function_id: int, bb_id: int,
                  text: str, ssa_name: str = "") -> int:
        node_id = self._next_node_id
        self._next_node_id += 1
        self._graph.nodes.append(IRNode(
            node_id=node_id, category=category, opcode=opcode,
            llvm_type=llvm_type, function_id=function_id,
            bb_id=bb_id, text=text, ssa_name=ssa_name,
        ))
        self._get_opcode_id(opcode)
        return node_id

    def _add_edge(self, src: int, dst: int, edge_type: EdgeType) -> None:
        self._graph.edges.append(IREdge(src=src, dst=dst, edge_type=edge_type))

    def _process_function(self, func: llvm.ValueRef) -> None:
        """Process one function: nodes + all edge types."""
        func_name = func.name
        func_id = self._func_idx
        self._graph.functions[func_name] = func_id
        self._func_idx += 1

        # Per-function mappings
        ssa_to_node: dict[str, int] = {}
        const_cache: dict[str, int] = {}
        # bb_label -> first node_id in that block (for control flow edges)
        bb_label_to_first_node: dict[str, int] = {}
        # Deferred edges
        deferred_data: list[tuple[str, int]] = []  # (src_ssa, dst_node)
        deferred_cf: list[tuple[int, str]] = []    # (src_node, target_bb_label)
        deferred_calls: list[tuple[int, str]] = [] # (caller_node, callee_name)

        func_entry_node: Optional[int] = None

        # --- Create argument nodes ---
        for arg in func.arguments:
            arg_text = str(arg).strip()
            arg_type = str(arg.type).strip()
            ssa_name = _extract_arg_ssa_name(arg_text)
            node_id = self._add_node(
                NodeCategory.ARGUMENT, "arg", arg_type,
                func_id, -1, arg_text, ssa_name,
            )
            if ssa_name:
                ssa_to_node[ssa_name] = node_id

        # --- Process blocks ---
        bb_local_idx = 0
        for bb in func.blocks:
            bb_id = self._bb_idx
            self._bb_idx += 1
            block_first_node: Optional[int] = None

            for inst in bb.instructions:
                inst_text = str(inst).strip()
                opcode = inst.opcode
                inst_type = str(inst.type).strip()
                ssa_name = _extract_ssa_name(inst_text)

                node_id = self._add_node(
                    NodeCategory.INSTRUCTION, opcode, inst_type,
                    func_id, bb_id, inst_text, ssa_name,
                )

                if block_first_node is None:
                    block_first_node = node_id
                if func_entry_node is None:
                    func_entry_node = node_id
                if ssa_name:
                    ssa_to_node[ssa_name] = node_id

                # --- DATA EDGES from operands ---
                for operand in inst.operands:
                    kind = operand.value_kind
                    if kind == llvm.ValueKind.basic_block:
                        continue
                    if kind == llvm.ValueKind.function:
                        continue
                    if kind == llvm.ValueKind.metadata_as_value:
                        continue

                    if kind == llvm.ValueKind.instruction:
                        op_ssa = _extract_ssa_name(str(operand).strip())
                        if op_ssa:
                            if op_ssa in ssa_to_node:
                                self._add_edge(ssa_to_node[op_ssa], node_id, EdgeType.DATA)
                            else:
                                deferred_data.append((op_ssa, node_id))
                    elif kind == llvm.ValueKind.argument:
                        op_ssa = _extract_arg_ssa_name(str(operand).strip())
                        if op_ssa and op_ssa in ssa_to_node:
                            self._add_edge(ssa_to_node[op_ssa], node_id, EdgeType.DATA)
                    elif self._is_constant_kind(kind):
                        const_text = str(operand).strip()
                        if const_text not in const_cache:
                            try:
                                c_type = str(operand.type).strip()
                            except Exception:
                                c_type = "unknown"
                            c_node = self._add_node(
                                NodeCategory.CONSTANT, "const", c_type,
                                func_id, -1, const_text,
                            )
                            const_cache[const_text] = c_node
                        self._add_edge(const_cache[const_text], node_id, EdgeType.DATA)

                # --- Collect CONTROL FLOW targets ---
                if opcode in ("br", "switch", "indirectbr", "invoke"):
                    for operand in inst.operands:
                        if operand.value_kind == llvm.ValueKind.basic_block:
                            label = _extract_bb_label_from_operand(str(operand))
                            if label:
                                deferred_cf.append((node_id, label))

                # --- Collect CALL targets ---
                if opcode in ("call", "invoke"):
                    for operand in inst.operands:
                        if operand.value_kind == llvm.ValueKind.function:
                            deferred_calls.append((node_id, operand.name))
                            break

            # Register this block's first node by its label.
            # In LLVM IR, unnamed blocks have numeric labels. The block
            # label is (first_instruction_ssa_number - 1) because the block
            # itself occupies one SSA slot before its first instruction.
            if block_first_node is not None:
                first_node = self._graph.nodes[block_first_node]
                if first_node.ssa_name:
                    num_str = first_node.ssa_name.lstrip('%')
                    if num_str.isdigit():
                        # Block label = first_inst_ssa - 1
                        block_label = str(int(num_str) - 1)
                        bb_label_to_first_node[block_label] = block_first_node
                    else:
                        # Named SSA variable - use as-is
                        bb_label_to_first_node[num_str] = block_first_node

            bb_local_idx += 1

        # Store function entry for call resolution
        if func_entry_node is not None:
            self._func_entry_nodes[func_name] = func_entry_node

        # --- Resolve deferred DATA edges (forward refs from phi) ---
        for src_ssa, dst_node in deferred_data:
            if src_ssa in ssa_to_node:
                self._add_edge(ssa_to_node[src_ssa], dst_node, EdgeType.DATA)

        # --- Resolve CONTROL FLOW edges ---
        for src_node, target_label in deferred_cf:
            if target_label in bb_label_to_first_node:
                self._add_edge(
                    src_node, bb_label_to_first_node[target_label], EdgeType.CONTROL
                )

        # --- Resolve CALL edges ---
        for caller_node, callee_name in deferred_calls:
            if callee_name in self._func_entry_nodes:
                self._add_edge(
                    caller_node, self._func_entry_nodes[callee_name], EdgeType.CALL
                )

    @staticmethod
    def _is_constant_kind(kind: llvm.ValueKind) -> bool:
        return kind in {
            llvm.ValueKind.constant_int,
            llvm.ValueKind.constant_fp,
            llvm.ValueKind.constant_pointer_null,
            llvm.ValueKind.constant_aggregate_zero,
            llvm.ValueKind.constant_expr,
            llvm.ValueKind.constant_array,
            llvm.ValueKind.constant_struct,
            llvm.ValueKind.constant_vector,
            llvm.ValueKind.constant_data_array,
            llvm.ValueKind.constant_data_vector,
            llvm.ValueKind.undef_value,
            llvm.ValueKind.poison_value,
        }


def build_graph_from_ir(ir_text: str) -> IRGraph:
    """Build a program graph from LLVM IR text.

    Args:
        ir_text: LLVM textual IR (e.g., output of `clang -S -emit-llvm`).

    Returns:
        An IRGraph with data flow, control flow, and call edges.
    """
    builder = IRGraphBuilder()
    return builder.build(ir_text)


def build_graph_from_file(ir_path: str) -> IRGraph:
    """Build a program graph from an LLVM IR file (.ll)."""
    with open(ir_path, "r") as f:
        ir_text = f.read()
    return build_graph_from_ir(ir_text)
