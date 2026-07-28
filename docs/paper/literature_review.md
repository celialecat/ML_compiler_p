# Literature Review and Positioning

This document is the annotated bibliography behind the Related Work section of
the paper (`paper.md`). It covers machine-learning-based compiler optimization,
program representations, graph neural networks, self-supervised learning, world
models, compiler verification, and large-scale datasets. For every work we give
its **citation key** (see `references.bib`), **main contribution**,
**limitations**, and an explicit **comparison with our approach**.

> **Scientific-integrity note.** Citation keys and metadata are drawn from the
> author's knowledge of the literature. They correspond to real, well-known
> papers, but exact years/venues should be double-checked against the original
> sources before submission. Entries we are least certain about are flagged with
> `⚠ verify`. We do **not** invent results or citations.

---

## 1. Classical ML compilers

### Milepost GCC — `fursin2011milepost`
- **Contribution.** One of the first production-scale uses of ML in a compiler:
  predicts good GCC optimization flags from static program features (a 55-feature
  vector) using nearest-neighbor / decision models, with a public training
  infrastructure (cTuning).
- **Limitations.** Hand-engineered scalar features; no notion of program
  structure; predicts coarse flag sets rather than fine-grained transformations;
  no correctness reasoning (relies on GCC being correct).
- **Comparison.** We replace hand-engineered features with a learned graph
  representation, and we add an explicit correctness layer (propose-then-verify)
  that Milepost does not have.

### OpenTuner — `ansel2014opentuner`
- **Contribution.** A general framework for program autotuning using ensembles of
  search techniques (AUC-bandit meta-search over hill climbing, evolutionary,
  etc.). Strong, widely-used baseline for flag/parameter search.
- **Limitations.** Pure black-box search; no learned program representation; must
  re-search from scratch for every new program (no transfer learning).
- **Comparison.** Our proposer can use the same kind of search (we implement
  random + hill-climbing search in `src/optimizer/propose.py`), but the long-term
  goal is to amortize search via a learned encoder that transfers across programs.

### MLGO — `trofin2021mlgo`
- **Contribution.** First framework to land learned policies (inlining-for-size,
  register allocation eviction) in *production* LLVM, trained with policy-gradient
  RL and evolution strategies. Demonstrates real binary-size/perf wins at scale.
- **Limitations.** Uses curated numeric features per decision; one model per
  optimization; no self-supervised pretraining; correctness is assumed from
  LLVM's existing pass implementation rather than independently verified.
- **Comparison.** MLGO is the most relevant production system. We differ by (i)
  targeting a *reusable* self-supervised representation rather than a per-task
  policy, and (ii) adding an independent verifier. We are a research prototype;
  MLGO is deployed — we do not claim parity on results.

### AutoPhase — `huang2020autophase`
- **Contribution.** Deep-RL for HLS phase ordering; shows RL can learn pass
  orderings competitive with or better than -O3 on HLS benchmarks; studies state
  representations for the pass-ordering MDP.
- **Limitations.** Domain-specific (HLS); reward is expensive to evaluate; uses
  histogram-style state features; no formal correctness guarantee.
- **Comparison.** We share the pass-ordering view but cast representation learning
  as the primary problem and add verification. RL-based proposal (Section on
  future work) is a natural extension of our proposer.

### NeuroVectorizer — `hajali2020neurovectorizer`
- **Contribution.** End-to-end deep RL to choose vectorization/interleaving
  factors, outperforming LLVM's cost-model-driven heuristic on several loops.
- **Limitations.** Single optimization (vectorization); embeddings from code2vec
  are not compiler-IR-native; no verification.
- **Comparison.** Illustrates that learned policies beat hand-tuned cost models
  for a specific transform; we aim for a representation that could feed many such
  policies.

### DeepTune — `cummins2017deeptune`
- **Contribution.** Learns optimization heuristics directly from source-code
  *token sequences* (LSTM), no feature engineering; applied to OpenCL thread
  coarsening and GPU/CPU device mapping.
- **Limitations.** Token/AST level (not IR); sequence model ignores graph
  structure; small datasets; later shown to be sensitive to spurious tokens.
- **Comparison.** We work at the IR graph level (closer to what the optimizer
  actually transforms) rather than source tokens.

### CompilerGym — `cummins2022compilergym`
- **Contribution.** Gym-style RL environments for compiler tasks (LLVM phase
  ordering, GCC flags, CUDA), with reproducible datasets, baselines, and leaderboards.
- **Limitations.** It is an *environment*, not a method; reward signals (codesize,
  runtime) are noisy/expensive; no built-in representation learning.
- **Comparison.** CompilerGym is the ideal evaluation harness for our proposer.
  We currently use our own LLVM driver; integrating CompilerGym is listed as
  future work for rigorous benchmarking.

### Bayesian optimization for compilers — `nardi2019bayesian` ⚠ verify
- **Contribution.** Frames compiler/parameter tuning as sample-efficient BO,
  effective when each evaluation is expensive.
- **Limitations.** Scales poorly with dimensionality; per-program search; no
  transferable representation.
- **Comparison.** Complementary search method; orthogonal to our representation
  contribution.

---

## 2. Learning on LLVM IR / assembly / program graphs

### ProGraML — `cummins2021programl`
- **Contribution.** The graph representation we build on: a per-instruction graph
  with control-, data-, and call-flow edges, used to learn classic data-flow
  analyses and downstream compiler tasks with a GGNN. Shows GNNs generalize
  data-flow analyses better than sequence/AST baselines.
- **Limitations.** Homogeneous message passing (GGNN) without global attention;
  representation learned per-task (supervised), not self-supervised; no
  factorized latent or correctness component.
- **Comparison.** **Our graph construction is ProGraML-like** (instructions,
  constants, args; data/control/call edges). We extend the *encoder* (GraphGPS:
  local GIN + global attention) and add a *self-supervised* factorized objective.

### inst2vec / NCC — `bennun2018ncc`
- **Contribution.** "Neural Code Comprehension": learns LLVM-IR statement
  embeddings (inst2vec) from contextual flow graphs, then uses them for downstream
  tasks; pioneering IR-level distributed representation.
- **Limitations.** Statement-level skip-gram embeddings; loses higher-order graph
  structure; embeddings are static (not contextual to the whole program).
- **Comparison.** We learn *contextual* whole-graph embeddings via a GNN rather
  than static per-statement vectors.

### IR2Vec — `venkatakeerthy2020ir2vec`
- **Contribution.** Scalable, flow-aware LLVM-IR embeddings built from a learned
  hierarchy (entity/type/symbolic), no expensive training per program; strong on
  device mapping and similar tasks.
- **Limitations.** Embeddings are largely engineered/closed-form over IR entities;
  not end-to-end learned with a deep encoder; no self-supervision objective like
  JEPA/VICReg.
- **Comparison.** IR2Vec is an excellent cheap baseline encoder; we target a
  trainable deep encoder with anti-collapse SSL objectives.

### Learning to Represent Programs with Graphs — `allamanis2018programs`
- **Contribution.** Foundational: represents programs as graphs (AST + data/control
  edges) and uses GGNNs for VarMisuse/VarNaming; established program-graphs + GNN
  as a paradigm.
- **Limitations.** Source/AST level (not IR); supervised; tasks are code-quality,
  not optimization.
- **Comparison.** We adopt the program-graph paradigm but at IR level and for
  optimization + SSL.

### code2vec / code2seq — `alon2019code2vec`, `alon2019code2seq`
- **Contribution.** AST-path-based distributed representations of code for method
  naming and captioning; very influential.
- **Limitations.** Source/AST level; path-bag loses global structure; not IR; not
  optimization-aware.
- **Comparison.** Used by NeuroVectorizer; we argue IR graphs are more faithful to
  what optimizers manipulate.

### CodeBERT / GraphCodeBERT — `feng2020codebert`, `guo2021graphcodebert`
- **Contribution.** Transformer LMs pretrained on source code (GraphCodeBERT adds
  data-flow). Strong for code search/understanding.
- **Limitations.** Source-token level; pretraining objective (MLM) is not tailored
  to optimization or IR semantics; no correctness guarantees.
- **Comparison.** Our predictive (JEPA-style) objective operates in latent space
  on IR graphs rather than masked tokens on source.

---

## 3. Graph neural network architectures

| Arch | Key ref | One-line | Fit for compiler graphs |
|---|---|---|---|
| GCN | `kipf2017gcn` | spectral-inspired mean aggregation | weak: over-smooths, low expressivity |
| GraphSAGE | `hamilton2017graphsage` | sampled neighbor aggregation | scalable but limited expressivity |
| GAT | `velickovic2018gat` | attention over neighbors | good for heterogeneous edges, still local |
| GIN | `xu2019gin` | sum aggregation = 1-WL expressive | **strong**: distinguishes near-isomorphic programs (O1 vs O2) |
| Graph Transformer / Graphormer | `dwivedi2020gt`, `ying2021graphormer` | global attention + structural encodings | captures long-range dataflow; O(N²) |
| GraphGPS | `rampasek2022gps` | **local MPNN + global attention + PE** | **best fit**: locality *and* long-range, modular |
| SAN | `kreuzer2021san` | spectral attention transformer | strong but heavier, spectral PE cost |
| HGT | `hu2020hgt` | per-type attention for heterogeneous graphs | natural for typed nodes/edges |
| MPNN (framework) | `gilmer2017mpnn` | unifying message-passing abstraction | conceptual backbone |

- **Why GraphGPS for us.** Compiler graphs need both *local structural*
  reasoning (def-use neighborhoods, where GIN's 1-WL expressivity matters for
  telling apart structurally similar IR) and *long-range* reasoning
  (interprocedural data flow, loop-carried dependencies, where global attention
  helps). GraphGPS is exactly this hybrid and is modular. **This is what we
  implement** (`src/encoder_v2/gnn_encoder.py`): `GINEConv` local layers +
  multi-head global attention + FFN, with degree/random-walk positional encodings.
- **Limitations of our choice.** Global attention is O(N²) in nodes per graph;
  large functions need attention sparsification or sampling (future work). HGT-style
  per-type attention (true heterogeneous graph) is a promising upgrade we have not
  yet implemented.

---

## 4. Self-supervised learning

### JEPA (position) — `lecun2022jepa`
- **Contribution.** Argues for *joint-embedding predictive architectures*:
  predict latent representations of targets from context, in representation space,
  rather than reconstructing inputs or contrasting negatives.
- **Limitations.** Position paper; no single recipe; collapse must be handled by
  architecture/regularization.
- **Comparison.** We adopt the JEPA philosophy (predict latents across views/scales)
  and prevent collapse with VICReg + explicit inter-centroid repulsion.

### I-JEPA — `assran2023ijepa`
- **Contribution.** Concrete image JEPA: predict representations of masked target
  blocks from a context block using a ViT predictor; strong, efficient SSL without
  hand-crafted augmentations.
- **Limitations.** Image-specific masking; predictor design tuned for ViT patches.
- **Comparison.** We translate masked-target prediction to *program graphs*
  (masked subgraphs / different -O views) and use a cross-attention predictor.

### VICReg / VICRegL — `bardes2022vicreg`, `bardes2022vicregl`
- **Contribution.** Variance-Invariance-Covariance regularization prevents collapse
  *without* negatives or momentum encoders; VICRegL adds local feature matching.
- **Limitations.** Sensitive to loss weighting; variance hinge ill-defined for tiny
  batches (we guard for batch<2 in `jepa_objective.py`).
- **Comparison.** **VICReg is our anti-collapse backbone.** Our addition is an
  explicit *inter-centroid repulsion* term that pushes *different programs'*
  centroids apart — attraction-plus-repulsion, not just per-dimension variance.

### Barlow Twins — `zbontar2021barlow`
- **Contribution.** Redundancy reduction: drive cross-correlation of two views'
  embeddings toward the identity. Elegant, negative-free.
- **Limitations.** Needs large embedding dimension; whitening-like behavior is
  sensitive to batch statistics.
- **Comparison.** Our cross-covariance disentanglement term is Barlow-Twins-like
  but applied *across factors* (z_sem ⊥ z_opt ⊥ z_mem) to encourage factorization.

### BYOL / SimSiam — `grill2020byol`, `chen2021simsiam`
- **Contribution.** Collapse avoidance via predictor + stop-gradient (and momentum
  target in BYOL), no negatives.
- **Limitations.** Collapse-avoidance is subtle/empirical; sensitive to predictor
  and EMA settings.
- **Comparison.** We use a predictor (cross-attention) in the JEPA spirit but rely
  on VICReg+repulsion for collapse prevention rather than stop-grad tricks.

### SimCLR — `chen2020simclr`
- **Contribution.** Strong contrastive SSL with large batches and heavy
  augmentations + NT-Xent loss.
- **Limitations.** Needs many negatives / huge batches; augmentations are
  domain-specific and can break program semantics if naively applied.
- **Comparison.** We avoid negative sampling (VICReg) and design
  *semantics-preserving* compiler augmentations.

### Graph SSL — `you2020graphcl`, `velickovic2019dgi`, `hou2022graphmae`
- **Contribution.** GraphCL (augmentation-based contrastive), DGI (mutual-info
  maximization), GraphMAE (masked feature reconstruction) adapt SSL to graphs.
- **Limitations.** Generic graph augmentations (edge perturbation, node drop) are
  *not* semantics-preserving for programs.
- **Comparison.** Our augmentations are compiler-aware (equivalent pass sequences,
  SSA renaming, dead-code insertion, instruction scheduling) so positives are
  truly semantics-preserving.

---

## 5. World models / latent predictive control

### World Models — `ha2018worldmodels`
- **Contribution.** Learn a latent dynamics model (VAE + RNN) and plan/act in
  latent space.
- **Comparison.** Conceptually, an optimizer is an agent transforming a program;
  a JEPA encoder could be the *state representation* of such a world model over IR.

### Dreamer (v1–v3) — `hafner2020dreamer`, `hafner2023dreamerv3`
- **Contribution.** Learn behaviors purely from latent imagination; DreamerV3
  works across many domains with fixed hyperparameters.
- **Comparison.** Suggests a path to a "compiler world model": predict latent
  effect of a pass, plan pass sequences in latent space, verify before applying.

### MuZero — `schrittwieser2020muzero`
- **Contribution.** Plans with a learned latent model (no given dynamics) via MCTS;
  superhuman in games.
- **Comparison.** MuZero-style latent planning over pass sequences is an attractive
  successor to our current greedy/hill-climbing proposer (future work).

> **Honest take.** These connections are *motivational*. We do **not** implement a
> world model or latent planner yet; our proposer is search-based.

---

## 6. Compiler verification

### Translation Validation — `pnueli1998tv`
- **Contribution.** Foundational idea: instead of verifying the compiler, verify
  *each compilation* by proving source/target equivalence.
- **Comparison.** This is exactly our propose-then-verify philosophy at the level
  of individual pass sequences.

### Alive / Alive2 — `lopes2015alive`, `lopes2021alive2`
- **Contribution.** Alive verifies LLVM peephole optimizations; Alive2 does
  *bounded* translation validation of real LLVM IR via SMT (handles undef/poison,
  memory), and has found dozens of real LLVM bugs.
- **Limitations.** Bounded (loops unrolled to a bound); SMT timeouts on large
  functions; engineering-heavy.
- **Comparison.** Alive2 is the gold standard we point to. **Our `src/verifier`
  is a *simplified* Z3 translation validator** for straight-line integer IR
  (no loops/memory/floats) — a teaching/prototype stand-in, not a replacement.
  We are explicit about this gap.

### CompCert — `leroy2009compcert`
- **Contribution.** A C compiler whose correctness is *machine-checked in Coq*;
  the strongest possible guarantee.
- **Limitations.** Enormous proof effort; fixed, hand-written passes; not
  applicable to neural decision-makers.
- **Comparison.** We deliberately do **not** verify the network. We verify the
  *output* of each transformation, so the (unverified) network can only ever
  affect performance, never correctness — provided the verifier is sound.

### Souper — `sasnauskas2017souper`
- **Contribution.** A synthesizing superoptimizer for LLVM that uses an SMT solver
  to discover and verify peephole optimizations.
- **Comparison.** Souper *finds* verified rewrites; we *propose* pass sequences and
  verify them. Souper-style synthesis is a candidate "proposer" backend.

### Csmith / YARPGen / EMI — `yang2011csmith`, `livinskii2020yarpgen`, `le2014emi`
- **Contribution.** Random program generators (Csmith, YARPGen) and equivalence-
  modulo-inputs (EMI) for differential compiler testing; collectively found
  hundreds of GCC/LLVM bugs.
- **Limitations.** Differential testing finds bugs but is *not* a proof; coverage
  depends on the generator.
- **Comparison.** **We integrate YARPGen differential testing** as Stage 2 of our
  pipeline (`src/verifier/differential.py`) to complement SMT proofs with
  empirical stress testing.

---

## 7. Cost models / learned performance prediction

### Ithemal — `mendis2019ithemal`
- **Contribution.** LSTM basic-block throughput predictor, far more accurate than
  analytic models (llvm-mca).
- **Comparison.** A learned `SpeedupEstimator`/throughput head (we stub one in
  `src/encoder_v2/auxiliary_tasks.py`) could be trained on Ithemal-style targets.

### Halide auto-scheduler / AutoTVM / Ansor — `adams2019halide`, `chen2018tvm`, `zheng2020ansor`
- **Contribution.** Learned cost models + search for tensor/array program
  schedules; major real-world speedups.
- **Comparison.** Same recipe (learned cost model + search) in a different domain;
  validates the "learned proposer + cheap evaluator" design.

---

## 8. Large-scale datasets

| Dataset | Ref | Scale / content | Strengths | Limitations |
|---|---|---|---|---|
| ProGraML | `cummins2021programl` | ~250k LLVM-IR graphs | graph-native, flow labels | task-specific labels |
| ExeBench | `armengolestape2022exebench` | ~5M C functions, many *executable* | runnable → real dynamic signals | harness/deps complexity |
| AnghaBench | `dasilva2021anghabench` | ~1M *compilable* C benchmarks | compiles cleanly at scale | mostly small functions |
| LLVM test-suite | `llvmtestsuite` ⚠ verify | curated programs + perf tests | real perf measurement | small, not ML-scale |
| SPEC CPU 2017 | `spec2017` ⚠ verify | industry-standard benchmarks | gold-standard perf | licensed, small N |
| The Stack / BigCode | `kocetkov2022stack` | TB-scale source from GitHub | huge, diverse | source not IR; licensing/dedup |

- **How much data?** Self-supervised graph pretraining in related domains
  typically needs 10^5–10^7 graphs to see strong transfer. A realistic plan:
  pretrain on AnghaBench/ExeBench-scale IR (10^6 functions × multiple -O levels →
  10^6–10^7 graphs), then fine-tune/evaluate on LLVM test-suite + SPEC.

---

## Phase 2 — Honest positioning of our work

We separate claims into four buckets. **No performance numbers are claimed beyond
what we actually measured** (verification counts, test counts, graph sizes).

### What already exists (we reuse / re-implement, not novel)
- **ProGraML-style IR graph** (instructions/const/args; data/control/call edges).
  Implemented in `src/graph/`. *Not novel* — faithful re-implementation.
- **GraphGPS encoder** (GIN local + global attention + PE). Implemented in
  `src/encoder_v2/gnn_encoder.py`. *Not novel architecture* — we apply an existing
  recipe to compiler graphs.
- **VICReg anti-collapse SSL.** *Not novel* — we use it as the backbone.
- **Propose-then-verify / translation validation / YARPGen differential testing.**
  *Not novel concepts* — Alive2, Pnueli et al., YARPGen. Our verifier is a
  *simplified* prototype.

### What is genuinely novel (modest, and unvalidated empirically)
1. **The specific combination**: a *factorized* (`z_sem | z_opt | z_mem`),
   JEPA-style self-supervised IR-graph encoder **coupled to** a propose-then-verify
   correctness layer, in one framework. We are not aware of a prior system that
   unifies SSL IR representation learning *and* per-transformation formal/differential
   verification.
2. **Inter-centroid repulsion** added to VICReg for program embeddings: an explicit
   repulsion term between *program centroids* (not just per-dimension variance),
   intended to improve separation of distinct programs while keeping different -O
   views of the *same* program together. (Implemented; **not yet shown to help**
   empirically — that is an ablation we specify, not a result we claim.)
3. **Three-way latent factorization with cross-covariance disentanglement**
   (semantics ⊥ optimization-profile ⊥ memory-behavior), with the training setup
   that z_sem is invariant to -O level and z_opt is invariant to program identity.

### What is incremental
- Cross-attention predictor instead of an MLP (standard idea ported to graphs).
- Compiler-aware augmentations (each individually known; the *curated set* is a
  small contribution).
- Auxiliary multitask heads (pass/speedup/-O prediction) — standard multitask SSL.

### What is missing (required before any performance claim)
- **A trained model.** The encoder is currently **randomly initialized**; we report
  no learned-representation quality.
- **Speedup / transfer / accuracy numbers.** None measured. Requires the dataset
  pipeline + training + a benchmark harness (CompilerGym/LLVM test-suite/SPEC).
- **A real verifier.** Replace the simplified Z3 TV with **Alive2** for loops,
  memory, floats, undef/poison.
- **Scale.** Current graphs are tiny (≤ ~110 nodes). O(N²) global attention and
  SMT verification must be stress-tested on real functions.

---

## Phase 3 — Concrete architecture improvements suggested by the literature

Prioritized (high → low expected impact). Each is justified by a cited work.

1. **Swap simplified Z3 TV → Alive2** (`lopes2021alive2`). Highest impact on the
   *soundness* of the central claim. Removes the "straight-line integer only"
   restriction.
2. **Train with a real data pipeline** at AnghaBench/ExeBench scale
   (`dasilva2021anghabench`, `armengolestape2022exebench`). Without this there is
   no representation-quality story.
3. **True heterogeneous graph + HGT-style typed attention** (`hu2020hgt`) and
   richer edges (dominance, memory-dependence, def-use), per ProGraML's evidence
   that flow edges matter (`cummins2021programl`).
4. **Hierarchical / multi-scale JEPA** (instruction → block → function →
   program), predicting coarse latents from fine ones (`lecun2022jepa`,
   `assran2023ijepa`). Programs are inherently multi-scale.
5. **Latent-planning proposer** (MuZero/Dreamer-style, `schrittwieser2020muzero`,
   `hafner2023dreamerv3`) using JEPA embeddings as the RL state, replacing greedy
   search. Verifier remains the safety net.
6. **Learned throughput head trained on Ithemal-style targets**
   (`mendis2019ithemal`) to give the proposer a fast, accurate reward.
7. **Attention sparsification** (e.g., neighbor/expander attention as in GPS
   variants) to handle large functions within the O(N²) budget.

These are recommendations; the paper marks them as proposed/future, not done.
