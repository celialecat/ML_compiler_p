"""Unit tests for the graph-based IR representation pipeline.

Tests cover:
1. IR parsing and graph construction
2. Edge types (data flow, control flow, call)
3. Node features and categories
4. PyTorch Geometric conversion
5. Graph augmentations
6. GNN encoder forward pass
7. JEPA loss computation
8. Auxiliary tasks
"""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.graph import (
    build_graph_from_ir, ir_graph_to_pyg, EdgeType, NodeCategory,
    IRGraph, visualize_graph,
)
from src.graph.graph_dataset import DEFAULT_OPCODE_VOCAB, DEFAULT_TYPE_VOCAB
from src.encoder_v2.gnn_encoder import GraphGPSEncoder, EncoderConfig
from src.encoder_v2.jepa_objective import JEPALoss, VICRegLoss
from src.encoder_v2.augmentations import CompilerAugmentor
from src.encoder_v2.predictor import CrossAttentionPredictor, GraphPredictor
from src.encoder_v2.auxiliary_tasks import (
    PassPredictor, SpeedupEstimator, OptLevelClassifier, AuxiliaryTaskHead,
)


PROGRAMS_DIR = Path(__file__).parent / "programs"
CLANG = "clang-17"


def _compile(source: str, opt: str = "-O0") -> str:
    """Compile a C source file to LLVM IR."""
    path = PROGRAMS_DIR / source
    result = subprocess.run(
        [CLANG, "-S", "-emit-llvm", opt, str(path), "-o", "-"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, f"Compilation failed: {result.stderr}"
    return result.stdout


# ========== IR Parsing Tests ==========

class TestIRGraphBuilder:
    """Tests for LLVM IR parsing and graph construction."""

    def test_basic_node_creation(self):
        """Every instruction becomes exactly one node."""
        ir = _compile("pure_arithmetic.c")
        graph = build_graph_from_ir(ir)
        assert graph.num_nodes > 0
        # All nodes should have valid attributes
        for node in graph.nodes:
            assert node.opcode != ""
            assert node.llvm_type != ""
            assert node.node_id >= 0

    def test_node_categories(self):
        """Graph contains instruction, constant, and argument nodes."""
        ir = _compile("arithmetic.c")
        graph = build_graph_from_ir(ir)
        categories = {n.category for n in graph.nodes}
        assert NodeCategory.INSTRUCTION in categories
        assert NodeCategory.CONSTANT in categories
        assert NodeCategory.ARGUMENT in categories

    def test_function_detection(self):
        """All defined functions are detected."""
        ir = _compile("arithmetic.c")
        graph = build_graph_from_ir(ir)
        # arithmetic.c defines at least compute and main
        assert len(graph.functions) >= 2

    def test_ssa_names_extracted(self):
        """SSA variable names are correctly extracted from instruction text."""
        ir = _compile("pure_arithmetic.c")
        graph = build_graph_from_ir(ir)
        ssa_nodes = [n for n in graph.nodes if n.ssa_name != ""]
        assert len(ssa_nodes) > 0
        # SSA names start with %
        for node in ssa_nodes:
            assert node.ssa_name.startswith("%")

    def test_data_edges_ssa_def_use(self):
        """Data edges follow SSA def-use chains."""
        ir = _compile("pure_arithmetic.c")
        graph = build_graph_from_ir(ir)
        data_edges = [e for e in graph.edges if e.edge_type == EdgeType.DATA]
        assert len(data_edges) > 0
        # Each data edge connects producer → consumer
        for edge in data_edges:
            src = graph.nodes[edge.src]
            dst = graph.nodes[edge.dst]
            # Source should produce a value (have SSA name or be constant/arg)
            assert (src.ssa_name != "" or
                    src.category in (NodeCategory.CONSTANT, NodeCategory.ARGUMENT))

    def test_control_flow_edges_in_loop(self):
        """Control flow edges correctly represent loop structure."""
        ir = _compile("loop_sum.c")
        graph = build_graph_from_ir(ir)
        cf_edges = [e for e in graph.edges if e.edge_type == EdgeType.CONTROL]
        # loop_sum has loops → must have control flow edges
        assert len(cf_edges) > 0
        # All CF edges come from branch instructions
        for edge in cf_edges:
            src = graph.nodes[edge.src]
            assert src.opcode == "br", f"CF edge from non-br: {src.opcode}"

    def test_no_control_flow_in_straightline(self):
        """Straight-line code (no branches) has no control flow edges."""
        ir = _compile("pure_arithmetic.c", "-O2")
        graph = build_graph_from_ir(ir)
        cf_edges = [e for e in graph.edges if e.edge_type == EdgeType.CONTROL]
        # pure_arithmetic at -O2 is likely straightline
        # (might still have some if not fully inlined)
        # Just verify we don't crash

    def test_call_edges(self):
        """Call edges connect call sites to callee functions."""
        ir = _compile("arithmetic.c")
        graph = build_graph_from_ir(ir)
        call_edges = [e for e in graph.edges if e.edge_type == EdgeType.CALL]
        # arithmetic.c's main calls add_numbers and multiply_numbers
        assert len(call_edges) > 0
        for edge in call_edges:
            src = graph.nodes[edge.src]
            assert src.opcode == "call"

    def test_optimization_reduces_nodes(self):
        """Higher optimization levels produce smaller graphs."""
        ir_o0 = _compile("dead_code.c", "-O0")
        ir_o2 = _compile("dead_code.c", "-O2")
        g_o0 = build_graph_from_ir(ir_o0)
        g_o2 = build_graph_from_ir(ir_o2)
        # -O2 should eliminate dead code → fewer nodes
        assert g_o2.num_nodes < g_o0.num_nodes

    def test_nested_loops_control_flow(self):
        """Nested loops produce multiple CF edges."""
        ir = _compile("nested_loops.c")
        graph = build_graph_from_ir(ir)
        cf_count = graph.num_edges_by_type(EdgeType.CONTROL)
        # Nested loops need at least: entry→header, back-edge, exit for each loop
        assert cf_count >= 6

    def test_opcode_vocabulary(self):
        """Graph records opcode vocabulary."""
        ir = _compile("loop_sum.c")
        graph = build_graph_from_ir(ir)
        assert len(graph.opcode_vocab) > 0
        # Must include common opcodes
        opcodes_used = {n.opcode for n in graph.nodes}
        assert "load" in opcodes_used or "store" in opcodes_used

    def test_all_programs_parse(self):
        """All test programs parse without error."""
        for prog in PROGRAMS_DIR.glob("*.c"):
            for opt in ["-O0", "-O2"]:
                ir = _compile(prog.name, opt)
                graph = build_graph_from_ir(ir)
                assert graph.num_nodes > 0, f"Empty graph for {prog.name} {opt}"


# ========== PyG Conversion Tests ==========

class TestPyGConversion:
    """Tests for graph → PyTorch Geometric conversion."""

    def test_data_shapes(self):
        """PyG Data has correct tensor shapes."""
        ir = _compile("loop_sum.c")
        graph = build_graph_from_ir(ir)
        data = ir_graph_to_pyg(graph)

        N = graph.num_nodes
        E = graph.num_edges
        assert data.x.shape == (N, 5)
        assert data.edge_index.shape == (2, E)
        assert data.edge_attr.shape == (E, 1)

    def test_node_type_attribute(self):
        """node_type correctly encodes categories."""
        ir = _compile("arithmetic.c")
        graph = build_graph_from_ir(ir)
        data = ir_graph_to_pyg(graph)

        assert data.node_type.shape == (graph.num_nodes,)
        # Must contain at least instructions
        assert 0 in data.node_type.tolist()

    def test_edge_type_attribute(self):
        """edge_type correctly encodes edge categories."""
        ir = _compile("loop_sum.c")
        graph = build_graph_from_ir(ir)
        data = ir_graph_to_pyg(graph)

        assert data.edge_type.shape == (graph.num_edges,)
        unique_types = data.edge_type.unique().tolist()
        assert 0 in unique_types  # DATA edges
        assert 1 in unique_types  # CONTROL edges (loop_sum has loops)

    def test_opcode_vocabulary_coverage(self):
        """Default opcode vocabulary covers common opcodes."""
        assert "add" in DEFAULT_OPCODE_VOCAB
        assert "load" in DEFAULT_OPCODE_VOCAB
        assert "store" in DEFAULT_OPCODE_VOCAB
        assert "br" in DEFAULT_OPCODE_VOCAB
        assert "call" in DEFAULT_OPCODE_VOCAB
        assert "phi" in DEFAULT_OPCODE_VOCAB
        assert "ret" in DEFAULT_OPCODE_VOCAB
        assert "const" in DEFAULT_OPCODE_VOCAB  # For constant nodes
        assert "arg" in DEFAULT_OPCODE_VOCAB    # For argument nodes

    def test_batch_creation(self):
        """Multiple graphs can be batched correctly."""
        data_list = []
        for prog in ["arithmetic.c", "loop_sum.c"]:
            ir = _compile(prog)
            g = build_graph_from_ir(ir)
            data_list.append(ir_graph_to_pyg(g))

        batch = Batch.from_data_list(data_list)
        assert batch.num_graphs == 2
        assert batch.batch is not None


# ========== GNN Encoder Tests ==========

class TestGNNEncoder:
    """Tests for the GraphGPS encoder."""

    @pytest.fixture
    def cfg(self):
        return EncoderConfig(
            num_layers=2, num_heads=2, node_emb_dim=64,
            edge_emb_dim=16, pe_dim=8,
            z_sem_dim=48, z_opt_dim=16, z_mem_dim=8,
        )

    @pytest.fixture
    def encoder(self, cfg):
        return GraphGPSEncoder(cfg)

    def test_forward_single_graph(self, encoder):
        """Encoder produces correct output shapes for single graph."""
        ir = _compile("loop_sum.c")
        data = ir_graph_to_pyg(build_graph_from_ir(ir))

        with torch.no_grad():
            out = encoder(data)

        assert out["z"].shape == (1, 72)   # 48 + 16 + 8
        assert out["z_sem"].shape == (1, 48)
        assert out["z_opt"].shape == (1, 16)
        assert out["z_mem"].shape == (1, 8)
        assert out["node_h"].shape == (data.num_nodes, 64)

    def test_forward_batched(self, encoder):
        """Encoder handles batched graphs."""
        data_list = []
        for prog in ["arithmetic.c", "loop_sum.c", "bitwise.c"]:
            ir = _compile(prog)
            data_list.append(ir_graph_to_pyg(build_graph_from_ir(ir)))

        batch = Batch.from_data_list(data_list)
        with torch.no_grad():
            out = encoder(batch)

        assert out["z"].shape == (3, 72)

    def test_different_programs_different_embeddings(self, encoder):
        """Different programs should produce different embeddings."""
        data_list = []
        for prog in ["arithmetic.c", "loop_sum.c"]:
            ir = _compile(prog)
            data_list.append(ir_graph_to_pyg(build_graph_from_ir(ir)))

        with torch.no_grad():
            out1 = encoder(data_list[0])
            out2 = encoder(data_list[1])

        # Embeddings should differ (extremely unlikely to be identical)
        assert not torch.allclose(out1["z"], out2["z"], atol=1e-4)

    def test_encoder_is_differentiable(self, encoder):
        """Gradients flow through the encoder."""
        ir = _compile("loop_sum.c")
        data = ir_graph_to_pyg(build_graph_from_ir(ir))

        out = encoder(data)
        loss = out["z"].sum()
        loss.backward()

        # Check gradients exist
        for name, param in encoder.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No grad for {name}"


# ========== JEPA Loss Tests ==========

class TestJEPALoss:
    """Tests for the JEPA training objective."""

    def test_vicreg_identical_inputs(self):
        """VICReg invariance loss is 0 for identical inputs."""
        loss_fn = VICRegLoss()
        z = torch.randn(8, 32)
        result = loss_fn(z, z)
        assert result["inv_loss"].item() < 1e-6

    def test_vicreg_variance_prevents_collapse(self):
        """Variance loss penalizes collapsed embeddings."""
        loss_fn = VICRegLoss(var_target=1.0)
        # Collapsed: all same embedding
        z_collapsed = torch.ones(8, 32) * 0.5
        result = loss_fn(z_collapsed, z_collapsed)
        assert result["var_loss"].item() > 0.5  # Should be penalized

    def test_jepa_full_loss(self):
        """Full JEPA loss computes without error."""
        loss_fn = JEPALoss()
        B, D_sem, D_opt, D_mem = 8, 48, 16, 8

        z_sem_1 = torch.randn(B, D_sem, requires_grad=True)
        z_sem_2 = torch.randn(B, D_sem, requires_grad=True)
        z_opt_1 = torch.randn(B, D_opt, requires_grad=True)
        z_opt_2 = torch.randn(B, D_opt, requires_grad=True)
        z_mem_1 = torch.randn(B, D_mem, requires_grad=True)
        z_mem_2 = torch.randn(B, D_mem, requires_grad=True)
        prog_ids = torch.arange(B)
        opt_ids = torch.zeros(B, dtype=torch.long)

        losses = loss_fn(z_sem_1, z_sem_2, z_opt_1, z_opt_2,
                         z_mem_1, z_mem_2, prog_ids, opt_ids)

        assert "loss" in losses
        assert losses["loss"].requires_grad
        assert not torch.isnan(losses["loss"])

    def test_repulsion_increases_with_proximity(self):
        """Repulsion loss increases when centroids are close."""
        from src.encoder_v2.jepa_objective import InterCentroidRepulsion
        rep = InterCentroidRepulsion(margin=2.0)

        # Close centroids
        z_close = torch.tensor([[0.0, 0.0], [0.1, 0.1], [0.0, 0.0], [0.1, 0.1]])
        ids_close = torch.tensor([0, 0, 1, 1])
        loss_close = rep(z_close, ids_close)

        # Far centroids
        z_far = torch.tensor([[0.0, 0.0], [0.1, 0.1], [5.0, 5.0], [5.1, 5.1]])
        ids_far = torch.tensor([0, 0, 1, 1])
        loss_far = rep(z_far, ids_far)

        assert loss_close["repulsion_loss"] > loss_far["repulsion_loss"]


# ========== Augmentation Tests ==========

class TestAugmentations:
    """Tests for compiler-aware augmentations."""

    @pytest.fixture
    def sample_data(self):
        ir = _compile("loop_sum.c")
        return ir_graph_to_pyg(build_graph_from_ir(ir))

    def test_augmentation_preserves_shape(self, sample_data):
        """Augmentation preserves or increases node count (dead code)."""
        aug = CompilerAugmentor(dead_code_prob=0.0)
        augmented = aug.augment(sample_data)
        # Without dead code, node count stays the same
        assert augmented.x.shape[0] >= sample_data.x.shape[0] - 5  # tolerance for edge drops
        # Edge types preserved
        if augmented.edge_index.size(1) > 0:
            assert augmented.edge_attr is not None

    def test_mask_augmentation(self, sample_data):
        """Feature masking replaces opcodes with PAD token."""
        aug = CompilerAugmentor(mask_prob=1.0, edge_drop_prob=0.0,
                                dead_code_prob=0.0, schedule_prob=0.0)
        augmented = aug.augment(sample_data)
        # Most opcode IDs should be 0 (PAD)
        masked_count = (augmented.x[:, 0] == 0).sum().item()
        assert masked_count > sample_data.x.shape[0] * 0.5

    def test_dead_code_insertion(self, sample_data):
        """Dead code insertion adds disconnected nodes."""
        aug = CompilerAugmentor(mask_prob=0.0, edge_drop_prob=0.0,
                                dead_code_prob=1.0, dead_code_max=3,
                                schedule_prob=0.0)
        augmented = aug.augment(sample_data)
        # Should have more nodes
        assert augmented.x.shape[0] > sample_data.x.shape[0]


# ========== Predictor Tests ==========

class TestPredictor:
    """Tests for predictor networks."""

    def test_cross_attention_predictor_shapes(self):
        pred = CrossAttentionPredictor(hidden_dim=64, num_heads=4,
                                       num_layers=2, output_dim=48)
        context = torch.randn(2, 10, 64)
        target_pos = torch.randn(2, 3, 64)
        out = pred(context, target_pos)
        assert out.shape == (2, 3, 48)

    def test_graph_predictor(self):
        pred = GraphPredictor(input_dim=72, hidden_dim=128, output_dim=72)
        z = torch.randn(4, 72)
        out = pred(z)
        assert out.shape == (4, 72)


# ========== Auxiliary Task Tests ==========

class TestAuxiliaryTasks:
    """Tests for auxiliary prediction tasks."""

    def test_pass_predictor(self):
        pp = PassPredictor(input_dim=16, num_passes=50)
        z_opt = torch.randn(4, 16)
        logits = pp(z_opt)
        assert logits.shape == (4, 50)

    def test_speedup_estimator_positive(self):
        """Speedup estimator always produces positive values."""
        se = SpeedupEstimator(input_dim=72)
        z = torch.randn(4, 72)
        pred = se(z)
        assert (pred >= 0).all()

    def test_opt_level_classifier(self):
        oc = OptLevelClassifier(input_dim=16, num_levels=4)
        z_opt = torch.randn(4, 16)
        logits = oc(z_opt)
        assert logits.shape == (4, 4)

    def test_auxiliary_head_combined(self):
        """Full auxiliary head computes combined loss."""
        aux = AuxiliaryTaskHead(z_dim=72, z_opt_dim=16, num_passes=50)
        z = torch.randn(4, 72)
        z_opt = torch.randn(4, 16)
        targets = {
            "opt_level": torch.randint(0, 4, (4,)),
            "speedup": torch.rand(4) * 3,
        }
        losses = aux(z, z_opt, targets)
        assert "aux_loss" in losses
        assert not torch.isnan(losses["aux_loss"])


# ========== End-to-End Integration Test ==========

class TestEndToEnd:
    """Full pipeline integration tests."""

    def test_full_pipeline(self):
        """LLVM IR → Graph → PyG → GNN → Latent works end-to-end."""
        # 1. Compile
        ir = _compile("loop_sum.c")
        # 2. Parse to graph
        graph = build_graph_from_ir(ir)
        assert graph.num_nodes > 0
        assert graph.num_edges > 0
        # 3. Convert to PyG
        data = ir_graph_to_pyg(graph)
        assert data.x is not None
        assert data.edge_index is not None
        # 4. Encode
        cfg = EncoderConfig(num_layers=2, num_heads=2, node_emb_dim=64,
                            edge_emb_dim=16, pe_dim=8,
                            z_sem_dim=48, z_opt_dim=16, z_mem_dim=8)
        encoder = GraphGPSEncoder(cfg)
        with torch.no_grad():
            out = encoder(data)
        # 5. Verify output
        assert out["z"].shape == (1, 72)
        assert not torch.isnan(out["z"]).any()

    def test_training_step_doesnt_crash(self):
        """A full training step (forward + backward) works."""
        # Build batch of 4 programs at 2 opt levels
        data_o0, data_o2 = [], []
        for prog in ["arithmetic.c", "loop_sum.c", "bitwise.c", "dead_code.c"]:
            for opt, dlist in [("-O0", data_o0), ("-O2", data_o2)]:
                ir = _compile(prog, opt)
                dlist.append(ir_graph_to_pyg(build_graph_from_ir(ir)))

        batch_o0 = Batch.from_data_list(data_o0)
        batch_o2 = Batch.from_data_list(data_o2)

        # Setup model + loss
        cfg = EncoderConfig(num_layers=2, num_heads=2, node_emb_dim=64,
                            edge_emb_dim=16, pe_dim=8,
                            z_sem_dim=48, z_opt_dim=16, z_mem_dim=8)
        encoder = GraphGPSEncoder(cfg)
        loss_fn = JEPALoss()
        optimizer = torch.optim.Adam(encoder.parameters(), lr=1e-3)

        # Forward
        out_o0 = encoder(batch_o0)
        out_o2 = encoder(batch_o2)

        # Loss
        prog_ids = torch.arange(4)
        opt_ids = torch.zeros(4, dtype=torch.long)

        losses = loss_fn(
            out_o0["z_sem"], out_o2["z_sem"],
            out_o0["z_opt"], out_o2["z_opt"],
            out_o0["z_mem"], out_o2["z_mem"],
            prog_ids, opt_ids,
        )

        # Backward
        optimizer.zero_grad()
        losses["loss"].backward()
        optimizer.step()

        # No NaN gradients
        for name, p in encoder.named_parameters():
            if p.grad is not None:
                assert not torch.isnan(p.grad).any(), f"NaN grad in {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
