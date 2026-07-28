"""Tests for the training pipeline: config, splits, loss, trainer, eval."""
from __future__ import annotations

import torch
from torch_geometric.data import Data

from src.encoder_v2.jepa_objective import FactorizedJEPALoss
from src.encoder_v2.gnn_encoder import GraphGPSEncoder, EncoderConfig
from src.training.config import Config
from src.training.data import GraphCorpus, make_splits


def _toy_graph(program_id: int, opt_level: int, n: int = 6) -> Data:
    """A small but valid PyG graph with the fields the encoder expects."""
    torch.manual_seed(program_id * 10 + opt_level)
    edge_index = torch.stack([
        torch.arange(n - 1), torch.arange(1, n)
    ]).long()
    e = edge_index.size(1)
    data = Data(
        x=torch.zeros(n, 5),
        edge_index=edge_index,
        edge_attr=torch.randint(0, 3, (e, 1)).float(),
        num_nodes=n,
    )
    data.node_type = torch.randint(0, 3, (n,))
    data.opcode_id = torch.randint(0, 10, (n,))
    data.type_id = torch.randint(0, 5, (n,))
    data.edge_type = torch.randint(0, 3, (e,))
    data.program_id = torch.tensor([program_id], dtype=torch.long)
    data.opt_level = torch.tensor([opt_level], dtype=torch.long)
    return data


def _toy_corpus(n_programs: int = 8, n_levels: int = 4):
    return [_toy_graph(p, l) for p in range(n_programs) for l in range(n_levels)]


def test_factorized_loss_finite_and_backward():
    enc = GraphGPSEncoder(EncoderConfig(num_layers=2))
    from torch_geometric.data import Batch
    graphs = _toy_corpus(4, 4)
    batch = Batch.from_data_list(graphs)
    prog = torch.tensor([p for p in range(4) for _ in range(4)])
    opt = torch.tensor([l for _ in range(4) for l in range(4)])
    out = enc(batch)
    loss_fn = FactorizedJEPALoss()
    losses = loss_fn(out["z_sem"], out["z_opt"], out["z_mem"], prog, opt)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    grads = [p.grad for p in enc.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_loss_ablation_switches_change_terms():
    z_sem = torch.randn(16, 8, requires_grad=True)
    z_opt = torch.randn(16, 4, requires_grad=True)
    z_mem = torch.randn(16, 4, requires_grad=True)
    prog = torch.tensor([p for p in range(4) for _ in range(4)])
    opt = torch.tensor([l for _ in range(4) for l in range(4)])

    full = FactorizedJEPALoss()(z_sem, z_opt, z_mem, prog, opt)
    assert "rep_sem" in full and "dis_sem_opt" in full

    no_rep = FactorizedJEPALoss(use_repulsion=False)(z_sem, z_opt, z_mem, prog, opt)
    assert "rep_sem" not in no_rep

    no_dis = FactorizedJEPALoss(use_disentanglement=False)(
        z_sem, z_opt, z_mem, prog, opt)
    assert "dis_sem_opt" not in no_dis


def test_program_disjoint_splits(tmp_path):
    graphs = _toy_corpus(10, 4)
    path = tmp_path / "ds.pt"
    torch.save(graphs, path)
    splits = make_splits(str(path), 0.6, 0.2, 0.2, seed=0)
    sets = {k: {int(d.program_id) for d in v} for k, v in splits.items()}
    # no program appears in two splits
    assert not (sets["train"] & sets["val"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["val"] & sets["test"])
    # every -O view of a program stays together (4 views each)
    for v in splits.values():
        from collections import Counter
        c = Counter(int(d.program_id) for d in v)
        assert all(cnt == 4 for cnt in c.values())


def test_corpus_batches_group_structure():
    corpus = GraphCorpus(_toy_corpus(8, 4))
    seen = 0
    for batch, prog, opt in corpus.iter_batches(programs_per_batch=4, seed=0):
        assert batch.num_graphs == prog.numel() == opt.numel()
        # each batch has 4 opt levels per sampled program
        assert set(opt.tolist()) <= {0, 1, 2, 3}
        seen += 1
    assert seen >= 1


def test_no_attention_and_no_local_gnn_configs_run():
    from torch_geometric.data import Batch
    batch = Batch.from_data_list(_toy_corpus(2, 2))
    for kwargs in ({"use_global_attention": False}, {"use_local_gnn": False}):
        enc = GraphGPSEncoder(EncoderConfig(num_layers=2, **kwargs))
        out = enc(batch)
        assert out["z"].shape[0] == 4 and torch.isfinite(out["z"]).all()


def test_trainer_smoke(tmp_path):
    graphs = _toy_corpus(10, 4)
    ds = tmp_path / "ds.pt"
    torch.save(graphs, ds)
    cfg = Config()
    cfg.data.dataset_path = str(ds)
    cfg.train.epochs = 2
    cfg.train.programs_per_batch = 4
    cfg.train.out_dir = str(tmp_path / "run")
    cfg.train.tensorboard = False
    cfg.model.num_layers = 2
    from src.training.trainer import JEPATrainer
    summary = JEPATrainer(cfg).train()
    assert summary["num_parameters"] > 0
    assert (tmp_path / "run" / "checkpoints" / "last.pt").exists()
    assert (tmp_path / "run" / "history.csv").exists()


def test_config_yaml_roundtrip(tmp_path):
    cfg = Config()
    cfg.loss.use_repulsion = False
    cfg.model.num_layers = 3
    p = tmp_path / "c.yaml"
    cfg.to_yaml(p)
    cfg2 = Config.from_yaml(p)
    assert cfg2.loss.use_repulsion is False
    assert cfg2.model.num_layers == 3
