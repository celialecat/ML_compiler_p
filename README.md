# ml-compiler-opt

A compiler optimization system with formal verification, implementing a **propose-then-verify** architecture for safe, ML-guided LLVM pass selection.

## Architecture

```
                          propose-then-verify
                          
Source C program
    |
    v
[clang -O0] --> baseline LLVM IR
    |
    v
[Pass Proposer] --> candidate pass sequences
    |                  (standard O1/O2/O3, random, mutated, ML-guided)
    |
    v
[opt -passes=...] --> optimized LLVM IR
    |
    v
[Verification Pipeline]
    |
    +---> [Z3 Translation Validation]  -- SMT proof of equivalence
    |         (fast, symbolic, integer arithmetic subset)
    |
    +---> [Differential Testing]       -- execute both versions, compare outputs
    |         (slower, handles any compilable code)
    |
    +---> [YARPGen]                    -- random C programs without UB
              (stress-tests the compiler at scale)
    |
    v
ACCEPT / REJECT
```

The key insight from the [JEPA-COMPILER](https://github.com/samirobbinsss/JEPA-COMPILER) project: **the neural network does not need to be proven correct**. Safety comes from the verifier, not the proposer. The network is an optimistic guide; the verifier is the pessimistic guard.

## Components

### Optimizer (`src/optimizer/`)
- **`passes.py`** -- LLVM pass catalogue, sequencing, compilation utilities
- **`propose.py`** -- propose-then-verify loop: propose pass sequences, apply them, verify

### Verifier (`src/verifier/`)
- **`translation_validation.py`** -- Z3-based SMT verification of LLVM IR equivalence (integer arithmetic subset)
- **`differential.py`** -- differential testing: compile two versions, run, compare outputs; YARPGen integration
- **`pipeline.py`** -- combined verification: accepts transformation only if both TV and diff testing agree

### Encoder (`src/encoder/`)
- **`ir_features.py`** -- extract structural features from LLVM IR (instruction counts, opcode histograms, etc.)
- **`cost_model.py`** -- predict optimization level and relative performance from IR features

## Prerequisites

- **clang-17** and **opt-17** (LLVM 17)
- **z3-solver** (Python): `pip install z3-solver numpy`
- **YARPGen** (optional): build from https://github.com/intel/yarpgen

## Quick Start

```bash
# Install Python dependencies
pip install z3-solver numpy

# Run the full verification pipeline
python scripts/run_verification.py

# With custom paths
python scripts/run_verification.py \
    --clang clang-17 \
    --opt opt-17 \
    --yarpgen /path/to/yarpgen \
    --output results.json
```

## Research pipeline: graph representation + JEPA encoder

Beyond the verifier, the repo implements a graph-based learning pipeline
(LLVM IR → program graph → GraphGPS encoder → factorized JEPA latent) and a
fully reproducible training/evaluation/ablation workflow. See `docs/paper/` for
the write-up and `docs/guide.md` / `docs/guide_en.md` for accessible explanations.

```bash
# 0. deps (graph + training stack)
pip install -r requirements.txt

# 1. generate the reproducible corpus (800 programs, 8 families, seed=0)
python scripts/generate_corpus.py --out data/corpus --n-per-family 100 --seed 0

# 2. build program graphs at -O0..-O3  -> data/graphs/dataset.pt (3200 graphs)
python scripts/build_graph_dataset.py --source-dir data/corpus \
    --output-dir data/graphs --opt-levels -O0 -O1 -O2 -O3

# 3. train the factorized JEPA encoder (CPU ok; ~10 min, 80 epochs)
python scripts/train.py --epochs 80 --out runs/full

# 4. evaluate representation quality + render PCA/t-SNE/UMAP + training curves
python scripts/evaluate.py --run runs/full           # -> runs/full/eval.json

# 5. ablations (full vs no-repulsion/-disentangle/-factorization/vicreg-only/
#    no-attention/no-local-gnn)  -> runs/ablations/summary.{json,csv}
python scripts/run_ablations.py --epochs 60

# 6. verification metrics (success/reject rates, soundness probe, latency)
python scripts/verification_metrics.py --n-programs 40    # -> runs/verification/

# 7. system benchmarks (latency/scalability/memory + LLVM -O baseline)
python scripts/benchmark.py --n-programs 60               # -> runs/benchmark/
```

Every run writes its exact `config.yaml` (dataclass round-trip), `history.csv`
(per-epoch losses), and checkpoints (`best.pt` = lowest val loss, `last.pt`).
Splits are **program-disjoint** and seeded for reproducibility.

### Learning components (`src/`)
- **`graph/`** — `ir_graph.py` (llvmlite IR → directed graph: data/control/call
  edges), `graph_dataset.py` (→ PyG `Data`), `graph_visualization.py` (NetworkX).
- **`encoder_v2/`** — `gnn_encoder.py` (GraphGPS: GIN + global attention),
  `jepa_objective.py` (group-structured factorized JEPA + inter-centroid
  repulsion), `predictor.py`, `augmentations.py`, `auxiliary_tasks.py`.
- **`training/`** — `config.py` (YAML config), `data.py` (splits + group-aware
  batching), `trainer.py` (warmup+cosine, checkpointing, logging),
  `evaluate.py` (probes/kNN/clustering/disentanglement).

## Verification Levels

| Level | Method                  | Guarantee                    | Speed   |
|-------|-------------------------|------------------------------|---------|
| 1     | Differential Testing    | "No bug found" (not a proof) | ~seconds per program |
| 2     | Z3 Translation Valid.   | **Proof** for this program    | ~ms for simple IR |
| 3     | YARPGen stress testing  | Statistical confidence        | ~seconds per random program |

A transformation is **accepted** only if no verification method rejects it.

## Improvements Applied (from JEPA-COMPILER Roadmap)

| ID  | Improvement | Status |
|-----|-------------|--------|
| P2  | Cost model on IR features (predicts optimization level) | Implemented |
| P4  | Dedup O2/O3 awareness (treats O2~O3 as equivalent) | Reflected in pass design |
| P5  | Better pass selection (beyond fixed O-levels) | Random + mutation search |
| P6  | Feature extraction from IR structure | Implemented (ir_features.py) |
| P9  | Closed-loop search -> verify -> benchmark | Implemented (propose.py + pipeline.py) |
