"""Integrated encoding pipeline: LLVM IR → Graph → GNN → Latent.

This module replaces the old feature extractor as the default pipeline.
The old scalar feature extractor (src/encoder/ir_features.py) remains
available for backward compatibility but is no longer the primary path.

Pipeline:
    LLVM IR text
        → IRGraphBuilder (parse + build graph)
        → ir_graph_to_pyg (convert to PyG Data)
        → GraphGPSEncoder (GNN forward pass)
        → factorized latent: [z_sem | z_opt | z_mem]
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import torch
from torch_geometric.data import Data, Batch

from src.graph import build_graph_from_ir, ir_graph_to_pyg
from src.encoder_v2.gnn_encoder import GraphGPSEncoder, EncoderConfig


class GraphEncodingPipeline:
    """End-to-end pipeline: source file → latent representation.

    Handles compilation, graph construction, and GNN encoding in
    a single call. Supports both single programs and batches.

    Args:
        encoder_cfg: Optional encoder configuration.
        clang: Path to clang binary.
        model_path: Optional path to pretrained encoder weights.
    """

    def __init__(
        self,
        encoder_cfg: Optional[EncoderConfig] = None,
        clang: str = "clang-17",
        model_path: Optional[str] = None,
    ):
        self.clang = clang
        self.cfg = encoder_cfg or EncoderConfig()
        self.encoder = GraphGPSEncoder(self.cfg)

        if model_path and Path(model_path).exists():
            state = torch.load(model_path, map_location="cpu")
            self.encoder.load_state_dict(state)

        self.encoder.eval()

    def encode_ir(self, ir_text: str) -> dict[str, torch.Tensor]:
        """Encode LLVM IR text into latent space.

        Args:
            ir_text: LLVM textual IR.

        Returns:
            Dict with 'z', 'z_sem', 'z_opt', 'z_mem', 'node_h'
        """
        graph = build_graph_from_ir(ir_text)
        data = ir_graph_to_pyg(graph)
        with torch.no_grad():
            return self.encoder(data)

    def encode_source(self, source_path: str, opt_level: str = "-O0"
                      ) -> dict[str, torch.Tensor]:
        """Compile and encode a C source file.

        Args:
            source_path: Path to .c file.
            opt_level: Optimization level to compile at.

        Returns:
            Dict with 'z', 'z_sem', 'z_opt', 'z_mem', 'node_h'
        """
        result = subprocess.run(
            [self.clang, "-S", "-emit-llvm", opt_level, source_path, "-o", "-"],
            capture_output=True, text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"Compilation failed: {result.stderr}")
        return self.encode_ir(result.stdout)

    def encode_batch(self, ir_texts: list[str]) -> dict[str, torch.Tensor]:
        """Encode a batch of LLVM IR texts.

        Args:
            ir_texts: List of LLVM IR strings.

        Returns:
            Dict with batched tensors (first dim = batch size)
        """
        data_list = []
        for ir in ir_texts:
            graph = build_graph_from_ir(ir)
            data_list.append(ir_graph_to_pyg(graph))

        batch = Batch.from_data_list(data_list)
        with torch.no_grad():
            return self.encoder(batch)

    def compare_programs(
        self, ir_text_1: str, ir_text_2: str
    ) -> dict[str, float]:
        """Compare two programs' latent representations.

        Useful for checking semantic equivalence (z_sem similarity)
        after optimization.

        Returns:
            Dict with cosine similarities for each sub-space.
        """
        out1 = self.encode_ir(ir_text_1)
        out2 = self.encode_ir(ir_text_2)

        cos = torch.nn.functional.cosine_similarity

        return {
            "z_sim": cos(out1["z"], out2["z"], dim=-1).mean().item(),
            "z_sem_sim": cos(out1["z_sem"], out2["z_sem"], dim=-1).mean().item(),
            "z_opt_sim": cos(out1["z_opt"], out2["z_opt"], dim=-1).mean().item(),
            "z_mem_sim": cos(out1["z_mem"], out2["z_mem"], dim=-1).mean().item(),
        }


def get_default_pipeline(model_path: Optional[str] = None) -> GraphEncodingPipeline:
    """Get the default graph encoding pipeline.

    This is the main entry point for encoding programs. Returns a
    pipeline with default configuration.

    Args:
        model_path: Optional path to pretrained weights.

    Returns:
        Configured GraphEncodingPipeline ready for inference.
    """
    return GraphEncodingPipeline(model_path=model_path)
