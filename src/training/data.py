"""Dataset loading, program-disjoint splits, and JEPA batch sampling.

The corpus is a list of PyG ``Data`` objects, each carrying ``program_id`` and
``opt_level``. For self-supervised training we group the multiple optimization
views of a program together: a batch samples ``B`` programs and stacks *all*
available ``-O`` views of each, yielding program groups (for ``z_sem``
invariance) and opt-level groups (for ``z_opt`` invariance) simultaneously.

Splits are **program-disjoint**: all views of a given program fall entirely in
one of train/val/test, so optimization views never leak across splits.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import torch
from torch_geometric.data import Batch, Data


def _load(path: str) -> list[Data]:
    data = torch.load(path, weights_only=False)
    return list(data)


def make_splits(
    dataset_path: str,
    train_frac: float,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> dict[str, list[Data]]:
    """Partition graphs into program-disjoint train/val/test splits."""
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    data = _load(dataset_path)
    prog_ids = sorted({int(d.program_id) for d in data})
    rng = random.Random(seed)
    rng.shuffle(prog_ids)

    n = len(prog_ids)
    n_train = int(round(train_frac * n))
    n_val = int(round(val_frac * n))
    train_ids = set(prog_ids[:n_train])
    val_ids = set(prog_ids[n_train:n_train + n_val])
    test_ids = set(prog_ids[n_train + n_val:])

    splits: dict[str, list[Data]] = {"train": [], "val": [], "test": []}
    for d in data:
        pid = int(d.program_id)
        if pid in train_ids:
            splits["train"].append(d)
        elif pid in val_ids:
            splits["val"].append(d)
        else:
            splits["test"].append(d)
    return splits


@dataclass
class GraphCorpus:
    """A split of graphs with program-grouped batch sampling."""
    graphs: list[Data]

    def __post_init__(self) -> None:
        self.by_program: dict[int, list[Data]] = {}
        for d in self.graphs:
            self.by_program.setdefault(int(d.program_id), []).append(d)
        self.program_ids = sorted(self.by_program)

    def __len__(self) -> int:
        return len(self.graphs)

    @property
    def num_programs(self) -> int:
        return len(self.program_ids)

    def iter_batches(self, programs_per_batch: int, seed: int, shuffle: bool = True):
        """Yield (Batch, program_ids[N], opt_level_ids[N]) tuples.

        Each batch contains all -O views of ``programs_per_batch`` programs.
        ``program_ids`` are remapped to a contiguous range per batch so loss
        grouping is index-friendly.
        """
        rng = random.Random(seed)
        order = list(self.program_ids)
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order), programs_per_batch):
            chosen = order[i:i + programs_per_batch]
            data_list: list[Data] = []
            prog_ids: list[int] = []
            opt_ids: list[int] = []
            for local_pid, pid in enumerate(chosen):
                for d in self.by_program[pid]:
                    data_list.append(d)
                    prog_ids.append(local_pid)
                    opt_ids.append(int(d.opt_level))
            if len(data_list) < 2:
                continue
            batch = Batch.from_data_list(data_list)
            yield (
                batch,
                torch.tensor(prog_ids, dtype=torch.long),
                torch.tensor(opt_ids, dtype=torch.long),
            )
