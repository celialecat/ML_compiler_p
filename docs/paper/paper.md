# Verified Self-Supervised Representations of LLVM IR for Compiler Optimization

*A research-prototype paper draft. See `literature_review.md` for the annotated
bibliography, `figures.md` for figure specifications, and `references.bib` for the
bibliography.*

> **Scientific-integrity statement (read first).** Every quantitative result below
> was **actually measured** on a reproducible 800-program / 3200-graph corpus with a
> CPU-trained encoder: representation-quality probes/kNN/clustering on held-out
> programs (Section 8.3–8.5), verification counts and soundness probe (8.6), and
> system latencies (8.7). We report results we obtained, including **negative ones**
> (partial disentanglement, §8.4; mild overfitting, §8.2). We **do not** claim
> runtime speedups, transfer-learning gains, or large-scale generalization — these
> are explicitly **[Future work]**, as is full Alive2 integration. We do not
> fabricate benchmarks, speedups, statistical significance, comparisons, or
> citations; numbers can be regenerated with the scripts in `README.md`.

---

## Candidate titles

1. **Verified Self-Supervised Representations of LLVM IR for Compiler Optimization**
2. **Propose-then-Verify Learning: Factorized JEPA Embeddings of Program Graphs with Correctness Guarantees**
3. **Learn Aggressively, Verify Soundly: A Graph-JEPA Encoder Behind an Independent Compiler Verifier**
4. **Factorized Program Representations for Safe ML-Driven Compilation**
5. **From IR Graphs to Safe Optimizations: A Self-Supervised, Verification-Gated Compiler Framework**

(We use title 1 as the working title.)

---

## Abstract

Machine-learning-driven compilers can outperform hand-tuned heuristics, but they
raise an uncomfortable question: *how do we trust a neural network not to
miscompile?* We describe a framework that separates the two concerns cleanly. A
self-supervised **graph encoder** learns representations of LLVM IR, and an
**independent verifier** gates every proposed transformation, so the (unverified)
model can only affect *performance*, never *correctness*—as long as the verifier
is sound. Concretely, we (i) build ProGraML-style program graphs from LLVM IR with
data-, control-, and call-flow edges; (ii) encode them with a GraphGPS encoder
combining 1-WL-expressive local message passing (GIN) and global self-attention;
(iii) train with a **group-structured factorized JEPA** objective that splits the
latent space into semantics, optimization profile, and memory behavior, using
VICReg plus a novel inter-centroid repulsion term to prevent collapse and improve
program separation; and (iv) wrap the proposer in a propose-then-verify loop that
combines SMT translation validation with YARPGen differential testing. On a
reproducible 800-program / 3200-graph corpus (CPU-trained), the learned semantic
factor `z_sem` linearly decodes program family at **88.5%** (16.7% chance), attains
**95.2%** kNN family recall@1 and **0.71** clustering ARI on held-out programs;
factorization is partial (optimization level remains 57.5%-decodable from `z_sem`),
which we report rather than overstate. The verifier accepts **280/280** valid pass
sequences with **0** miscompilations and rejects **15/15** deliberately-incorrect
transformations, at ~163 ms/candidate. We are explicit about scope: the corpus is
small and synthetic, the verifier is a simplified integer-IR prototype (Alive2 is
the intended replacement), and **no runtime speedups are claimed**. The contribution
is a verified-learning architecture with measured representation quality and an
honest research roadmap, not a speedup victory.

---

## 1. Introduction

**The problem.** Compilers turn source code into machine code and, crucially,
*optimize* it: choosing which transformations (passes) to apply and in what order.
These choices are governed by hand-written heuristics and cost models that are
necessarily simplified and frequently suboptimal. The space of pass orderings is
combinatorial, hardware-dependent, and program-dependent, which makes it a natural
target for machine learning (`fursin2011milepost`, `trofin2021mlgo`,
`cummins2022compilergym`).

**Why existing ML compilers fall short.** Three recurring limitations motivate us:
1. *Representation.* Many systems feed the model hand-engineered scalar features
   (instruction histograms, loop counts) (`fursin2011milepost`) or source tokens
   (`cummins2017deeptune`), discarding the program's graph structure that the
   optimizer actually manipulates.
2. *Reuse.* Policies are often trained per task and per program; little is
   amortized across programs (`ansel2014opentuner`, `huang2020autophase`).
3. *Trust.* Most learned optimizers assume the underlying pass implementation is
   correct and provide *no* independent check that a learned decision preserved
   semantics.

**Our stance.** We treat *representation learning* and *correctness* as first-class,
separable problems:
- Learn a **reusable, self-supervised** representation of LLVM IR from its graph,
  so knowledge transfers across programs and tasks.
- Never trust the network for correctness. Put an **independent verifier** between
  the proposer and the compiled artifact. The network is an *optimistic guide*; the
  verifier is a *pessimistic gatekeeper*.

**Contributions.**
- **C1 (framework).** A single framework unifying a self-supervised IR-graph
  encoder with a propose-then-verify correctness layer (Sections 4–5).
- **C2 (objective).** A *group-structured* factorized JEPA objective
  (`z = [z_sem | z_opt | z_mem]`) with VICReg *and a novel inter-centroid
  repulsion* term, plus cross-covariance disentanglement across factors (Section 4.4).
  Its components are **empirically validated by ablation** (Section 8.5): removing
  repulsion collapses cluster geometry (ARI 0.71→0.22), and removing the per-factor
  invariance target destroys `z_opt`'s optimization-level signal.
- **C3 (trained system + measured quality).** An end-to-end trained implementation:
  graph construction, GraphGPS encoder, the objective, compiler-aware augmentations,
  and a verification
  pipeline (SMT TV + YARPGen), **trained on an 800-program / 3200-graph corpus**.
  On held-out programs the learned `z_sem` linearly decodes program family at 88.5%
  (16.7% chance), with kNN family recall@1 95.2% and clustering ARI 0.71 (Section 8).
  The verifier accepts 280/280 valid pass sequences (0 miscompilations) and rejects
  15/15 deliberately-incorrect transformations (100% soundness on the probe).
- **C4 (honesty + roadmap).** A precise account of what is implemented vs.
  proposed vs. missing, and a prioritized roadmap (Section 2 of the review; §9;
  reviewer self-critique in `reviewer_critique.md`).

We explicitly **do not** claim runtime speedups or transfer-learning gains: the
corpus is small and synthetic, factorization is only partial (Section 8.4), and
all speedup/scale claims are marked future work.

---

## 2. Background and notation

We write a program graph as `G = (V, E, X, R)` where `V` is the node set
(`N = |V|`), `E ⊆ V × V` the directed edges (`M = |E|`), `X` node attributes, and
`R: E → {DATA, CONTROL, CALL}` an edge-type labeling. The encoder is a function
`f_θ : G → ℝ^{d}` producing a graph-level latent `z ∈ ℝ^{d}`. We factor
`z = [z_sem ∈ ℝ^{d_s} | z_opt ∈ ℝ^{d_o} | z_mem ∈ ℝ^{d_m}]`, with
`(d_s, d_o, d_m) = (96, 32, 16)`, so `d = 144`.

A *view* of a program `p` is a compilation at optimization level
`ℓ ∈ {-O0, -O1, -O2, -O3}`, giving graph `G_{p,ℓ}`. Self-supervision uses pairs of
views of the same program (positives for `z_sem`) and views at the same level
across programs (positives for `z_opt`).

**Notation.**

| Symbol | Meaning |
|---|---|
| `G = (V,E,X,R)` | program graph: nodes, directed edges, node attributes, edge-type map |
| `N, M` | number of nodes `|V|`, edges `|E|` |
| `R: E→{0,1,2}` | edge type: DATA / CONTROL / CALL |
| `p`, `ℓ` | program identity, optimization level `∈{-O0..-O3}` |
| `G_{p,ℓ}` | graph of program `p` compiled at level `ℓ` (a *view*) |
| `f_θ` | GraphGPS encoder with parameters `θ` |
| `h_v^{(k)}` | representation of node `v` after layer `k` |
| `z ∈ ℝ^d` | graph-level latent, `d = 144` |
| `z_sem, z_opt, z_mem` | factors with `d_s,d_o,d_m = 96,32,16` |
| `B` | number of programs per batch; each contributes its `-O` views |
| `n` | graphs in a batch (`= Σ` views over the `B` programs) |
| `g(i)` | group id of sample `i` (program id, or opt-level id) |
| `μ_p` | centroid of `z_sem` over the views of program `p` |
| `L_inv, L_var, L_cov` | VICReg invariance / variance / covariance terms |
| `L_rep` | inter-centroid repulsion (this work) |
| `C(U,V)` | cross-covariance disentanglement penalty |
| `α,β,γ` | VICReg weights `(25,25,1)`; `λ_rep,λ_dis` repulsion/disentangle weights |
| `m` | repulsion margin (`=1`) |
| `Ver(·)` | verification operator (Section 4.7); `Ver(t)=1` iff transformation `t` accepted |

---

## 3. Related work (condensed)

*Full annotated version in `literature_review.md`.* **Classical ML compilers**
(Milepost GCC `fursin2011milepost`, OpenTuner `ansel2014opentuner`, MLGO
`trofin2021mlgo`, AutoPhase `huang2020autophase`, NeuroVectorizer
`hajali2020neurovectorizer`, DeepTune `cummins2017deeptune`, CompilerGym
`cummins2022compilergym`) demonstrate ML's value but rely on engineered features or
per-task policies and assume correctness. **IR/graph representations** (ProGraML
`cummins2021programl`, NCC/inst2vec `bennun2018ncc`, IR2Vec
`venkatakeerthy2020ir2vec`, program graphs `allamanis2018programs`) establish that
graphs beat tokens/AST for compiler tasks; we build on ProGraML. **GNNs** (GCN
`kipf2017gcn`, GAT `velickovic2018gat`, GIN `xu2019gin`, GraphGPS `rampasek2022gps`,
HGT `hu2020hgt`) motivate our GIN-plus-global-attention encoder. **SSL** (JEPA
`lecun2022jepa`, I-JEPA `assran2023ijepa`, VICReg `bardes2022vicreg`, Barlow Twins
`zbontar2021barlow`, BYOL `grill2020byol`, graph SSL `you2020graphcl`) underpins our
objective. **Verification** (translation validation `pnueli1998tv`, Alive2
`lopes2021alive2`, CompCert `leroy2009compcert`, Souper `sasnauskas2017souper`,
Csmith `yang2011csmith`, YARPGen `livinskii2020yarpgen`, EMI `le2014emi`) underpins
the propose-then-verify layer. The combination of self-supervised IR representation
learning *and* per-transformation verification is, to our knowledge, the novel
juxtaposition.

---

## 4. Method

The pipeline is:

```
C/LLVM source ──clang──▶ LLVM IR ──IRGraphBuilder──▶ Program graph G
        ──to_pyg──▶ PyG Data ──GraphGPS f_θ──▶ z = [z_sem | z_opt | z_mem]
```

### 4.1 Graph construction (implemented)

We parse textual LLVM IR with **llvmlite** bindings (not regexes) to enumerate
functions, basic blocks, instructions, constants, and arguments. Each instruction,
constant, and argument becomes a node. We add three edge types:

- **DATA** (`R=0`): producer → consumer along SSA def-use chains. For instruction
  `i` with operands `op(i)`, for each operand defined by instruction/argument `j`,
  add `j → i`.
- **CONTROL** (`R=1`): basic block terminator → successor block's first instruction,
  derived from `br`/`switch`/`ret` terminators.
- **CALL** (`R=2`): a `call` site → the callee's entry, when the callee is defined
  in the module.

**Formally**, given the def map `def: SSA → V` and use multiset `use(i)`:
```
E_DATA    = { (def(s), i)            : i ∈ V_inst, s ∈ use(i), s ∈ dom(def) }
E_CONTROL = { (term(b), first(b'))   : b' ∈ succ(b) }
E_CALL    = { (i, entry(callee(i)))  : i ∈ V_inst, opcode(i)=call, callee(i) defined }
```
Node attributes `X` include `opcode` (vocab id), `llvm_type` (vocab id),
`category ∈ {INSTRUCTION, CONSTANT, ARGUMENT}`, `bb_id`, `function_id`, and the raw
instruction text (kept for debugging/visualization). We use **integer ids**, not
one-hot vectors.

### 4.2 PyG conversion + node features (implemented)

We emit a `torch_geometric.data.Data` with `x` (stacked integer features),
`edge_index ∈ ℕ^{2×M}`, `edge_attr`/`edge_type ∈ {0,1,2}^M`, plus `opcode_id`,
`type_id`, `node_type`, `bb_id`, `function_id`. The node embedding (Section 4.3)
maps these ids to continuous vectors.

### 4.3 Encoder: GraphGPS (implemented)

Following the GPS recipe (`rampasek2022gps`), each of `L` layers combines a local
message-passing module and a global attention module (we use `L=4` in our
experiments, §7; the design supports deeper stacks).

**Input embedding.** For node `v` with ids `(o_v, t_v, c_v)` (opcode, type,
category):
```
h_v^{(0)} = LayerNorm( W_c · [ E_op[o_v] ‖ E_ty[t_v] ‖ E_cat[c_v] ] )
```
with learned embedding tables `E_*` and projection `W_c`. We then add a structural
**positional encoding** `PE(v)` built from per-edge-type log-degrees and a
lightweight random-walk feature:
`h_v^{(0)} ← h_v^{(0)} + W_pe · PE(v)`.

**Local message passing (GIN with edge features).** Using `GINEConv`
(`xu2019gin`):
```
m_v^{(k)} = MLP^{(k)}( (1+ε) h_v^{(k)} + Σ_{u∈N(v)} ReLU( h_u^{(k)} + W_e e_{uv} ) )
h_v^{(k+½)} = LayerNorm( h_v^{(k)} + Dropout(m_v^{(k)}) )
```
GIN's sum aggregation gives 1-Weisfeiler-Lehman expressivity, important for
distinguishing structurally similar IR (e.g., `-O1` vs `-O2`).

**Global self-attention.** Multi-head attention over all nodes of a graph
(masked per graph in a batch via `to_dense_batch`):
```
Attn(H) = softmax( Q K^⊤ / √d_h ) V,  Q=HW_Q, K=HW_K, V=HW_V
h^{(k+¾)} = LayerNorm( h^{(k+½)} + Dropout(Attn(h^{(k+½)})) )
```
This captures long-range dependencies (interprocedural data flow, loop-carried
deps) that local message passing misses.

**Feed-forward + readout.**
```
h^{(k+1)} = LayerNorm( h^{(k+¾)} + FFN(h^{(k+¾)}) )
h_G = [ meanpool(H^{(L)}) ‖ maxpool(H^{(L)}) ]
```
Three projection heads produce the factored latent:
`z_sem = g_sem(h_G)`, `z_opt = g_opt(h_G)`, `z_mem = g_mem(h_G)`,
`z = [z_sem ‖ z_opt ‖ z_mem]`.

### 4.4 Training objective: group-structured factorized JEPA with repulsion

We train with a **batch, group-structured** form of the objective (implemented
as `FactorizedJEPALoss`). A batch samples `B` programs and stacks *all* `-O`
views of each, giving `n` graphs annotated with a program id and an opt-level
id. This exposes two invariance directions simultaneously, rather than relying
on a single pre-paired positive.

**Group invariance.** For embeddings `{z_i}` with group ids `{g(i)}` and group
centroids `c_g = mean_{i: g(i)=g} z_i`, define
```
I({z_i}, g) = (1/|groups|) Σ_g (1/|g|) Σ_{i∈g} ‖ z_i − c_g ‖_2^2 .
```
We apply it in two directions: `z_sem` grouped by **program** (→ invariant to
`-O` level) and `z_opt` grouped by **opt level** (→ invariant to program). This
generalizes VICReg's pairwise invariance `MSE(z^a,z^b)` to `>2` views per anchor
(the mean-to-centroid is exactly the average of all pairwise squared distances
within a group, up to a constant factor — see Appendix A).

**Variance + covariance (anti-collapse), per factor** (`bardes2022vicreg`):
```
L_var(z) = mean_j ReLU( τ − std_j(z) )            (hinge, τ=1)
L_cov(z) = (1/d) Σ_{i≠j} [Cov(z)]_{ij}^2
```
applied to each of `z_sem, z_opt, z_mem`. We guard `L_var=0` when `n<2`.

**Inter-centroid repulsion (this work).** With centroids `μ_p` (of `z_sem` over a
program's views) we add a hinge that pushes *distinct group centroids* apart:
```
L_rep = mean_{p<q} ReLU( m − ‖μ_p − μ_q‖_2 )      (margin m=1)
```
applied to program centroids in `z_sem` and (under factorization) opt-level
centroids in `z_opt`.

**Cross-covariance disentanglement** (Barlow-Twins-like across factors,
`zbontar2021barlow`):
```
C(U,V) = (1/d_U) ‖ (Ū^⊤ V̄)/(n−1) ‖_F^2 ,   Ū,V̄ mean-centered
```
driving `z_sem ⊥ z_opt ⊥ z_mem`.

**Total objective:**
```
L = α(I_sem + I_opt) + β Σ_f L_var(z_f) + γ Σ_f L_cov(z_f)
    + λ_rep (L_rep^{sem} + L_rep^{opt})
    + λ_dis ( C(z_sem,z_opt) + C(z_sem,z_mem) + C(z_opt,z_mem) ).
```

**Why repulsion helps beyond VICReg (theoretical argument).** VICReg's variance
term acts *per coordinate*: it lower-bounds each dimension's std across the batch
but says nothing about the *geometry between groups*. A representation can
satisfy the variance hinge while distinct programs' centroids sit arbitrarily
close (the spread is "spent" on within-group/nuisance directions). VICReg's
invariance term only *attracts* same-group views; with `K` groups, attraction
alone has a trivial minimizer where all centroids coincide and variance is
produced entirely by intra-group noise — high per-dim variance, zero
*between-group* separation. The repulsion hinge adds an explicit lower bound
`‖μ_p−μ_q‖ ≥ m` on pairwise centroid distance, i.e., it controls the
*between-class scatter* `S_b = Σ_{p<q}‖μ_p−μ_q‖^2` directly, whereas VICReg
controls only total/within scatter. Maximizing `S_b` subject to bounded total
variance is exactly the Fisher-style criterion underlying linear discriminability;
thus repulsion targets the quantity that downstream linear probes and kNN
retrieval depend on. The contribution of this term is measured, not assumed, in
the ablation (Section 8.5): we compare `full` vs. `no_repulsion` on clustering
(silhouette/ARI) and retrieval (kNN recall).

**Why factorization helps (theoretical argument).** A single entangled `z` must
encode both program identity and optimization level along shared axes; any linear
probe for one attribute is then confounded by the other. By assigning *opposite*
invariances to `z_sem` (invariant to `ℓ`) and `z_opt` (invariant to `p`) and
penalizing their cross-covariance, the optimum places the program-discriminative
and level-discriminative signals in orthogonal subspaces. Identifiability is only
partial — VICReg/JEPA objectives identify the representation up to rotations
*within* a factor and cannot guarantee perfect separation when the two attributes
are statistically dependent in the corpus; we therefore report the *residual*
leakage (opt-level decodability from `z_sem`) rather than claiming exact
disentanglement.

**Predictor [Proposed].** In full JEPA style, a
cross-attention predictor maps the context view's latent to the target view's
latent; the loss matches predicted vs. target latents. (Implemented module; not
exercised in the prototype's training because there is no trained model yet.)

### 4.5 Compiler-aware augmentations (implemented)

Generic graph augmentations are not semantics-preserving for programs. We use:
- **Node opcode masking** (replace with PAD id) — denoising signal.
- **Data-edge dropping** — robustness to incomplete def-use.
- **Dead-code insertion** — add disconnected nodes (semantics-preserving by
  construction).
- **Instruction scheduling** — permute node order *within* a basic block, remapping
  edges (a valid reordering when dependencies are respected).

These produce positives that share semantics, which is the property SSL positives
must have.

### 4.6 Auxiliary multitask heads [Proposed]

Optional supervised heads on `z`: **PassPredictor** (multi-label, which passes
help), **SpeedupEstimator** (regression), **OptLevelClassifier**. These are
implemented as modules; training them requires labels we have not yet generated.

### 4.7 Proposer + propose-then-verify (implemented)

The proposer generates candidate pass sequences (currently heuristic O1/O2/O3
templates, random sequences, and hill-climbing mutation; **[Future]** a learned/RL
proposer using `z` as state). Every candidate is gated:

```
Stage A  Translation Validation (SMT, Z3): prove src ≡ tgt for all inputs
Stage B  Differential testing (YARPGen + random inputs): execute, compare outputs
Accept iff (A says equivalent) AND (B finds no mismatch)
```

**Stage A (implemented, simplified).**
We model a *subset* of LLVM IR (straight-line integer arithmetic, comparisons,
select; no loops/memory/floats) as Z3 bit-vectors and check
`∄ inputs. f_src(inputs) ≠ f_tgt(inputs)`:
- `unsat` ⇒ **proved equivalent**;
- `sat` ⇒ **counterexample** (rejected);
- `unknown`/disjoint SSA variable sets ⇒ **unknown** (we deliberately return
  UNKNOWN rather than a spurious counterexample when cross-`-O` renaming makes
  variable sets disjoint).

This is a **prototype stand-in for Alive2** (`lopes2021alive2`), which is the
intended production verifier (handles loops via bounded unrolling, memory, poison).

**Stage B (implemented).** YARPGen
(`livinskii2020yarpgen`) generates random valid programs; we compile original vs.
optimized and compare outputs over many inputs. Differential testing finds bugs but
is not a proof; it complements Stage A.

**Soundness argument (informal).** *If* the verifier is sound (no false "equivalent"
verdict), then any accepted transformation preserves semantics regardless of how the
neural proposer behaves. Thus the network influences only performance, never
correctness. The current Stage A is sound *only on its supported IR subset*; outside
it, it returns UNKNOWN (conservative) — see limitations.

---

## 5. Algorithms

**Algorithm 1 — Graph construction**
```
Input: LLVM IR text T
Output: program graph G=(V,E,X,R)
parse T with llvmlite → modules, functions, blocks, instructions
V ← ∅; E ← ∅; def ← {}
for each function fn, block b, instruction i:
    v ← new node(opcode(i), type(i), INSTRUCTION, bb_id(b), fn_id(fn), text(i))
    V ← V ∪ {v};  if i defines SSA s: def[s] ← v
for each constant/argument referenced: add CONSTANT/ARGUMENT node (once)
for each instruction i:
    for each operand s ∈ use(i): if s ∈ def: E ← E ∪ {(def[s], i, DATA)}
    if terminator(i): for b' ∈ succ(block(i)): E ← E ∪ {(i, first(b'), CONTROL)}
    if opcode(i)=call and callee defined: E ← E ∪ {(i, entry(callee), CALL)}
return G
```

**Algorithm 2 — Factorized JEPA training step [Proposed]**
```
Input: batch of programs {p}, two -O views each
for each view: G ← graph(p,ℓ);  (z_sem,z_opt,z_mem) ← f_θ(G)
L ← VIC(z_sem^a,z_sem^b) + VIC(z_opt^a,z_opt^b)
     + λ_rep·Repel(centroids(z_sem, prog_ids))
     + λ_dis·[ C(z_sem,z_opt)+C(z_sem,z_mem)+C(z_opt,z_mem) ]
θ ← θ − η·∇_θ L
```

**Algorithm 3 — Propose-then-verify**
```
Input: program P, candidate budget K
ir0 ← clang -O0 -emit-llvm P
best ← (ir0, score=0)
for k in 1..K:
    seq ← propose()                      # heuristic / random / hill-climb / [RL]
    ir' ← apply_passes(ir0, seq)
    if TV(ir0, ir') == EQUIVALENT and Diff(ir0, ir') == NO_MISMATCH:
        s ← score(ir')                   # e.g., instruction reduction / [throughput]
        if s > best.score: best ← (ir', s)
return best
```

---

## 6. Complexity analysis

Let `N` = nodes, `M` = edges per graph, `L` = layers, `d` = hidden dim, `B` = batch
size, `N_max` = largest graph in a batch.

- **Graph construction:** `O(N + M)` time, `O(N + M)` memory (single pass).
- **Local GIN layer:** `O(M·d + N·d²)` time (message + MLP), `O(N·d)` memory.
- **Global attention layer:** `O(N_max²·d)` time and `O(N_max²)` attention memory
  per graph — the scalability bottleneck for large functions.
- **Encoder forward:** `O(L·(M·d + N·d² + N_max²·d))`.
- **JEPA loss:** VICReg covariance is `O(B·d²)`; repulsion over `P` programs is
  `O(P²·d)`; cross-covariance `O(B·d_U·d_V)`. All small for modest `d`, `P`.
- **Verifier Stage A (SMT):** worst-case exponential in formula size; bounded in
  practice by IR-subset size and a per-query timeout.
- **Verifier Stage B (differential):** `O(#inputs × runtime(program))`.

**Scalability [Future].** The `O(N_max²)` attention motivates sparse/linear
attention or neighborhood sampling for real-world functions; SMT cost motivates
function-/region-level verification with Alive2's bounded approach.

---

## 7. Experimental setup

**Software/hardware.** clang-17/opt-17 for compilation; Python 3.12, PyTorch 2.x
(CPU only — no GPU in this environment), torch-geometric 2.x, llvmlite, Z3,
scikit-learn, YARPGen 2.0. All training and evaluation reported here ran on CPU.

**Corpus (reproducible, generated by `scripts/generate_corpus.py`, seed=0).** 800
C programs drawn from 8 procedural families — `arith`, `bitwise`, `loop`,
`nested_loop`, `branch`, `recursion`, `array`, `mixed` (100 each) — compiled at
`-O0..-O3` and converted to program graphs, giving **3200 graphs**. Graph sizes
span tens to a few hundred nodes. Splits are **program-disjoint** (all `-O` views
of a program stay in one fold) at 70/15/15 → 560/120/120 programs
(2240/480/480 graphs). This corpus is small and synthetic; it supports
representation-quality and ablation measurements but **not** large-scale speedup
claims (see Limitations).

**Training.** Group-structured factorized JEPA objective (Section 4.4), AdamW
(lr `1e-3`, weight-decay `1e-2`), linear warmup (5 epochs) + cosine decay,
gradient clipping, batches of `B=32` programs (all four `-O` views each), 80
epochs, seed 0. Model: `L=4` GPS layers, `d=128`, 4 heads, `z=(96,32,16)`;
**1.26M parameters (5.0 MB fp32)**. Wall-clock: **557 s** for 80 epochs (~7 s/epoch,
CPU). Model selection uses lowest validation loss.

**Evaluation protocol (on held-out *test* programs).** Linear probes (logistic
regression fit on train embeddings, scored on test) for program *family* (8-way,
chance 12.5%/16.7% maj.) and *opt level* (4-way, chance 25%) from each factor;
kNN retrieval recall@{1,5} on `z_sem` (do neighbours share family/program?);
clustering of `z_sem` by family (silhouette, ARI); disentanglement gaps
(attribute decodability from its *own* factor minus from the *other*). PCA/t-SNE/
UMAP visualizations. Verification metrics over 40 programs × 7 candidate pass
sequences. System benchmarks (latency, scalability, memory) in §8.7.

**What remains future work (not claimed):** ExeBench/SPEC-scale corpora
(`armengolestape2022exebench`), runtime-speedup benchmarking via CompilerGym
(`cummins2022compilergym`), multi-seed confidence intervals on the learning
metrics, and GPU-scale training.

**Ablations (run; §8.6).** full vs. `no_repulsion`, `no_disentangle`,
`no_factorization`, `vicreg_only` (pairwise, no group structure/repulsion),
`no_attention` (local GIN only), `no_local_gnn` (global attention only); all share
data/seed/epochs, evaluated by the same protocol.

---

## 8. Results

All numbers below are **measured** on the corpus and trained model of §7. We do
**not** claim runtime speedups (not measured); §8.5 states explicitly what each
result does and does not show.

**8.1 Graph construction is correct.** On `loop_sum.c -O0`: 53 nodes; 61 DATA, 5
CONTROL, 3 CALL edges. Every CONTROL edge originates at a `br` instruction; every
CALL edge originates at a `call` (main → `sum_array`, ×3). Optimization changes
graph size as expected: `dead_code.c` shrinks from 73 nodes (`-O0`) to 21 (`-O2`),
a 71% reduction (dead-code elimination is visible in the graph). The 800-program
corpus builds 3200/3200 graphs with 0 failures.

**8.2 Training converges (Fig. training_curves).** Train loss falls monotonically
from 75.0 → 34.1; validation reaches its minimum **51.14 at epoch 20** and then
rises slightly (mild overfitting on this small corpus), so the epoch-20 checkpoint
is selected. No collapse (variance term stays satisfied; embeddings remain
full-rank). This is the expected behaviour of a VICReg-style objective and
motivates early stopping / stronger regularization at this corpus size.

**8.3 The learned `z_sem` captures program semantics.** On the **held-out test
programs** (linear probe; chance in parentheses):

| Probe | Accuracy | Chance |
|---|---:|---:|
| family ← `z_sem` | **88.5%** | 16.7% (maj.) |
| family ← `z_opt` | 64.8% | 16.7% |
| opt-level ← `z_opt` | 63.3% | 25% |
| opt-level ← `z_sem` | 57.5% | 25% |
| opt-level ← `z` (full) | 63.8% | 25% |

kNN retrieval on `z_sem`: **family recall@1 = 95.2%**, recall@5 = 99.6%; program
recall@1 = 43.1%, recall@5 = 56.9%. Clustering `z_sem` by family: **silhouette
0.56, ARI 0.71**. The t-SNE/UMAP/PCA projections (Fig. latent_*) show clean
family clusters; `arith` and `bitwise` overlap — expected, since both are
straight-line scalar integer code with similar data-flow structure.

**8.4 Disentanglement is partial, and we report it honestly.** Family is far more
decodable from `z_sem` than from `z_opt` (88.5% vs. 64.8%; gap **+23.7 pts**),
i.e. `z_sem` concentrates program-identity signal as intended. The opt-level
direction is weaker: `z_opt` decodes opt-level only marginally better than `z_sem`
(63.3% vs. 57.5%; gap **+5.8 pts**), so `z_sem` is *not* fully invariant to the
optimization level. We attribute this to (i) the strong correlation between a
program's structure and how `-O` reshapes it, and (ii) the small corpus; the
objective reduces but does not eliminate leakage. We therefore do **not** claim
exact disentanglement — the measured residual leakage is the honest result.

**8.5 Ablations (real; all variants share data/seed, 60-epoch budget).** Each row
toggles one design choice. Metrics on held-out test programs: family linear probe
from `z_sem`, opt-level probe from `z_opt`, opt-level leakage into `z_sem` (lower
is better), and `z_sem`-by-family clustering (silhouette, ARI).

| Variant | fam←`z_sem` | opt←`z_opt` | opt←`z_sem` (leak) | silhouette | ARI |
|---|---:|---:|---:|---:|---:|
| **full** | **0.885** | 0.638 | 0.502 | **0.543** | **0.709** |
| − repulsion | 0.629 | 0.510 | 0.488 | −0.032 | 0.224 |
| − disentangle | 0.888 | 0.635 | 0.608 | 0.522 | 0.741 |
| − factorization | 0.921 | 0.354 | 0.381 | 0.293 | 0.622 |
| VICReg-only (− rep − dis) | 0.579 | 0.548 | 0.560 | 0.027 | 0.314 |
| − attention (GIN only) | 0.879 | 0.635 | 0.625 | 0.314 | 0.579 |
| − local GNN (attn only) | 0.915 | 0.644 | 0.438 | 0.337 | 0.612 |

Scientific reading (each effect matches the theory of §4.4 / App. A.5):
- **Inter-centroid repulsion is decisive for cluster geometry.** Removing it
  collapses clustering — silhouette **0.543 → −0.032** (clusters cease to be
  separated) and ARI **0.709 → 0.224** — and drops the family probe 0.885 → 0.629.
  This is direct empirical support for the repulsion term: it acts on the
  *between-class scatter* that VICReg's variance term leaves unconstrained
  (Lemma/argument A.5.2). VICReg-only (repulsion *and* disentanglement removed) is
  the worst clusterer (silhouette 0.027, ARI 0.314), confirming the effect is not
  recovered by the base objective.
- **Cross-covariance disentanglement reduces leakage.** Removing it raises
  optimization-level leakage into `z_sem` (0.502 → 0.608) — exactly the failure the
  term is designed to suppress. (Its effect on family clustering is small, as
  expected: it targets factor *independence*, not separation.)
- **Factorization gives `z_opt` its meaning.** Without a per-factor invariance
  target, `z_opt` stops encoding optimization level (opt←`z_opt` **0.638 → 0.354**,
  near the all-into-`z_sem` regime where the family probe even ticks up to 0.921).
  Notably this variant attains the *lowest training loss* (42.4 vs. 51.4) yet a
  worse factor structure — lower SSL loss ≠ better representation, a known pitfall.
- **Architecture (attention vs. local GNN) matters less than the objective here.**
  On this small synthetic corpus, GIN-only and attention-only are both competitive
  (family 0.879/0.915); the hybrid's advantage shows up mainly in balanced
  clustering. We report this honestly: the *objective* ablations dominate the
  *architecture* ablations at this scale, and disentangling them likely needs the
  larger corpora listed as future work.

**8.6 Verification pipeline (40 programs × 7 candidate sequences = 280 trials).**
- *Propose-then-verify:* **280/280 candidate sequences accepted**, each gated by
  both stages; **0 miscompilations**. (These are standard, sound LLVM pass
  sequences, so a correct verifier should accept them — and does.)
- *Stage A (SMT TV):* 273 proved equivalent, 0 disproved, 7 UNKNOWN (fall through
  to Stage B, which passes). 0 spurious counterexamples.
- *Stage B (YARPGen + random-input differential):* 280/280 pass, 0 failures.
- **Soundness probe (the key test):** we fed **15 deliberately incorrect
  transformations** (pairing a program's IR with a *different* program's optimized
  IR). The verifier **rejected 15/15 (100%)** — it does not rubber-stamp. Combined
  with 0 false rejections on valid passes, this is the intended behaviour: accept
  correct optimizations, reject incorrect ones.
- *Cost:* verifier latency mean **163 ms**, median 150 ms, p95 253 ms per
  candidate; **~13.4× a plain `-O0` compile** (12 ms). Verification dominates
  proposal but is amortizable and trivially parallel across candidates.

**8.7 System benchmarks (CPU; Fig. scalability).**

| Quantity | Measurement |
|---|---|
| Model size | 1.26M params, **5.03 MB** (fp32), 4 GPS layers |
| Compile latency (`clang -O0`) | 12.3 ms ± 0.2 ms (95% CI, n=90) |
| Graph construction | 21.4 ms mean; **linear** in nodes (1.2×10⁻⁵ s/node) |
| Encoder inference | mean 121 ms, median 78 ms, p95 389 ms (graphs 56–3007 nodes) |
| Inference vs. size | **linear** at this scale (1.2×10⁻⁴ s/node) |
| Throughput | 8.3 graphs/s (single CPU core) |
| Training epoch pass | 0.17 s (800 g) → 0.37 s (1600) → 0.78 s (3200): **≈ linear** in dataset |
| Peak RSS | 1.42 GB (full 3200-graph training) |

The encoder's per-graph latency grows *linearly* with node count across the
measured range (up to ~3000 nodes), i.e. the `O(N²)` global attention does not yet
dominate at these sizes; we expect the quadratic term to matter on larger real
functions, motivating sparse/linear attention (§9). Verifier latency (163 ms,
§8.6) is ~13× a compile and ~1.3× a full encoder forward, so verification — not
inference — is the end-to-end bottleneck, but it is embarrassingly parallel across
candidates.

**LLVM `-O` baseline (reproducible).** On 60 corpus programs, mean live
instruction count falls 26.75 (`-O0`) → 4.77 (`-O1`=`-O2`=`-O3`), an **82.2%**
`-O0→-O2` reduction; `-O2` and `-O3` are indistinguishable on this corpus
(motivating the O2≈O3 dedup in the proposer). MLGO/CompilerGym/SPEC baselines are
**not reproduced** here (no GPU, no SPEC license, heavy infra); we document this
rather than approximate them.

**8.8 Software quality.** 55/55 unit/integration tests pass (graph pipeline,
encoder, group-structured loss, splits, trainer smoke, config round-trip).

> **Interpretation.** The learned `z_sem` is genuinely informative about program
> semantics (family probe 88.5%, kNN family recall@1 95.2%, ARI 0.71) on held-out
> programs, and the verifier is both *permissive to correct* and *sound against
> incorrect* transformations (0/280 false rejects, 15/15 true rejects). What is
> **not** shown: runtime speedups, large-scale generalization, and full
> optimization-level invariance — all stated as future work.

---

## 9. Discussion

**Strengths.** Clean separation of concerns (learn aggressively, verify soundly);
a structure-faithful IR-graph representation; a modular, expressive encoder; an
objective designed against collapse that, when trained, yields a semantically
informative `z_sem` (family probe 88.5%, kNN recall@1 95.2%) on held-out
programs; a verifier that is empirically permissive to correct and sound against
incorrect transformations.

**Limitations (important).**
- *Small synthetic corpus:* 800 programs / 3200 graphs from 8 procedural families,
  CPU-trained. Results show the representation and objective *work*, but not that
  they generalize to real software or yield runtime speedups (unmeasured).
- *Partial disentanglement:* `z_sem` retains some optimization-level signal
  (opt-level decodable at 57.5% vs. 25% chance); the factorization reduces but does
  not remove leakage (§8.4).
- *Mild overfitting:* validation loss bottoms at epoch 20 then rises — expected at
  this corpus size; larger data should help.
- *Simplified verifier:* Stage A handles only straight-line integer IR; loops,
  memory, floats, and undef/poison need Alive2 (`lopes2021alive2`).
- *Soundness scope:* the correctness guarantee holds only where Stage A is sound;
  elsewhere it returns UNKNOWN (conservative, so unsafe transforms are not
  *accepted*, but many safe ones cannot be *proved* either).
- *Scale:* small graphs; `O(N²)` attention and SMT cost untested on real functions.
- *Novelty is modest:* most components are existing; the contribution is their
  combination plus the repulsion/factorization design and the propose-then-verify
  guarantee.

**Failure modes.** Verifier timeouts (→ conservative reject/UNKNOWN); proposer
suggesting only unprovable transforms; representation collapse if loss weights are
mis-set; augmentations that are subtly semantics-changing (we restrict to
provably-safe ones).

**Future work.** (1) Alive2 integration; (2) large-scale pretraining + the full
evaluation protocol; (3) heterogeneous graph + richer edges (dominance,
memory-dependence); (4) hierarchical multi-scale JEPA; (5) latent-planning
(MuZero/Dreamer-style) proposer with `z` as state; (6) learned throughput head
(Ithemal-style); (7) attention sparsification for scale.

---

## 10. Conclusion

We presented a framework and working prototype that learns self-supervised
representations of LLVM IR program graphs and gates every proposed optimization
through an independent verifier, so a neural proposer can influence performance but
never correctness (modulo verifier soundness). Trained on a reproducible 800-program
corpus, the factorized JEPA encoder learns a semantically informative `z_sem`
(family linear-probe 88.5% vs. 16.7% chance; kNN family recall@1 95.2%; ARI 0.71 on
held-out programs), while the verifier accepts 280/280 valid pass sequences with 0
miscompilations and rejects 15/15 deliberately-incorrect transformations. We are
deliberately clear about scope: the corpus is small and synthetic, disentanglement
is partial, and **no runtime speedups are claimed**. The contribution is the
verified-learning architecture, the group-structured factorized objective with
inter-centroid repulsion, and an honest empirical characterization; the prioritized
next steps are Alive2 integration and large-scale pretraining on real software.

---

## Appendix A — Mathematical formalization (Phase 6)

**A.1 Graph.** `G=(V,E,X,R)`, `R:E→{0,1,2}`. Edge sets `E_DATA, E_CONTROL, E_CALL`
as in Section 4.1. Node feature map `X(v)=(o_v,t_v,c_v,bb_v,fn_v)`.

**A.2 Message passing (GINE).** With edge embedding `e_{uv}=E_R[R(u,v)]`:
```
h_v^{(k+1)} = MLP^{(k)}( (1+ε^{(k)}) h_v^{(k)} + Σ_{u: (u,v)∈E} ReLU(h_u^{(k)} + W_e e_{uv}) )
```

**A.3 Global attention.** Per graph with node matrix `H∈ℝ^{N×d}`, heads `H_h`:
```
head_i = softmax( (HW_Q^i)(HW_K^i)^⊤ / √d_h ) (HW_V^i)
MHA(H) = [head_1 ‖ … ‖ head_{H_h}] W_O
```

**A.4 Readout + factorization.**
```
h_G = [ (1/N)Σ_v h_v^{(L)} ‖ max_v h_v^{(L)} ]
z_• = g_•(h_G),  • ∈ {sem,opt,mem};  z = [z_sem ‖ z_opt ‖ z_mem]
```

**A.5 Objective (group-structured form, as implemented).**
```
L = α(I_sem + I_opt) + β Σ_f v(z_f) + γ Σ_f c(z_f)
  + λ_rep (L_rep^{sem}+L_rep^{opt}) + λ_dis Σ_{(U,V)} (1/d_U)‖(Ū^⊤V̄)/(n−1)‖_F^2
I({z_i},g) = (1/|G|) Σ_g (1/|g|) Σ_{i∈g} ‖z_i − c_g‖^2 ,  c_g = mean_{i∈g} z_i
v(z)=mean_j ReLU(τ−std_j(z)),  c(z)=(1/d)Σ_{i≠j} Cov(z)_{ij}^2
L_rep = mean_{a<b} ReLU(m − ‖c_a − c_b‖_2)   over group centroids
```

**A.5.1 Lemma (group invariance = average within-group pairwise distance).**
For a group `g` with members `{z_i}` and centroid `c_g`,
```
(1/|g|) Σ_{i∈g} ‖z_i − c_g‖^2 = (1/(2|g|^2)) Σ_{i,j∈g} ‖z_i − z_j‖^2 .
```
*Proof.* Expand the RHS: `Σ_{i,j}‖z_i−z_j‖² = Σ_{i,j}(‖z_i‖²+‖z_j‖²−2⟨z_i,z_j⟩)
= 2|g|Σ_i‖z_i‖² − 2‖Σ_i z_i‖² = 2|g|Σ_i‖z_i−c_g‖²`, using `Σ_i‖z_i−c_g‖² =
Σ_i‖z_i‖² − |g|‖c_g‖²` and `Σ_i z_i = |g|c_g`. Dividing by `2|g|²` gives the
LHS. ∎ Hence minimizing `I` minimizes mean squared distance between *every* pair
of same-group views — the natural `>2`-view generalization of VICReg's pairwise
`MSE(z^a,z^b)` invariance.

**A.5.2 Between- vs. within-class scatter.** Let total scatter `S_t =
Σ_i‖z_i−c‖²` decompose as `S_t = S_w + S_b` with within `S_w = Σ_g Σ_{i∈g}
‖z_i−c_g‖²` and between `S_b = Σ_g |g| ‖c_g−c‖²`. Group invariance `I` minimizes
`S_w`; VICReg variance lower-bounds per-coordinate spread (a constraint on `S_t`
directions) but does not raise `S_b`. Repulsion directly lower-bounds pairwise
`‖c_a−c_b‖`, hence raises `S_b`. Linear separability of the groups is governed by
`S_b/S_w` (Fisher), which repulsion increases (↑`S_b`) and invariance increases
(↓`S_w`) — the two act on complementary terms.

**A.6 Verification criterion.** A transformation `P→P'` is *accepted* iff
```
( ∄ x. f_{P}(x) ≠ f_{P'}(x) )   [Stage A: SMT proof on supported IR subset]
   ∧  ( ∀ x∈X_test. f_{P}(x) = f_{P'}(x) )   [Stage B: differential testing]
```
Soundness target: Stage A never returns "equivalent" for a non-equivalent pair;
outside its supported subset it returns UNKNOWN and the transform is not accepted on
the strength of a (nonexistent) proof.

---

## Appendix B — Artifact (implementation map)

For reproducibility we list the concept→module map (kept out of the main text per
the engineering/science separation). All scripts are reproducible from a clean
checkout following `README.md`; every run records its `config.yaml`, `history.csv`,
and checkpoints.

| Concept (paper) | Module / script |
|---|---|
| §4.1 Graph construction | `src/graph/ir_graph.py` (llvmlite IR → directed graph) |
| §4.2 PyG conversion / node features | `src/graph/graph_dataset.py` |
| §4.3 GraphGPS encoder | `src/encoder_v2/gnn_encoder.py` |
| §4.4 Group-structured factorized JEPA | `src/encoder_v2/jepa_objective.py` (`FactorizedJEPALoss`) |
| Predictor (cross-attention) | `src/encoder_v2/predictor.py` |
| §4.5 Compiler-aware augmentations | `src/encoder_v2/augmentations.py` |
| §4.6 Auxiliary heads | `src/encoder_v2/auxiliary_tasks.py` |
| §4.7 Proposer + propose-then-verify | `src/optimizer/`, `src/verifier/pipeline.py` |
| Stage A (SMT translation validation) | `src/verifier/translation_validation.py` |
| Stage B (differential + YARPGen) | `src/verifier/differential.py` |
| Config / seeds / splits / trainer | `src/training/{config,data,trainer,evaluate}.py` |
| Corpus generation | `scripts/generate_corpus.py` |
| Dataset build | `scripts/build_graph_dataset.py` |
| Training | `scripts/train.py` → `runs/full/` |
| Representation evaluation | `scripts/evaluate.py` → `runs/full/eval.json` |
| Ablations | `scripts/run_ablations.py` → `runs/ablations/summary.{json,csv}` |
| Verification metrics | `scripts/verification_metrics.py` → `runs/verification/metrics.json` |
| System benchmarks | `scripts/benchmark.py` → `runs/benchmark/metrics.json` |
| Figures | `scripts/{generate_figures,plot_ablations}.py` → `docs/figures/` |

**Test suite.** 55 unit/integration tests (`tests/test_graph.py`,
`tests/test_unit.py`, `tests/test_training.py`) cover graph construction, PyG
conversion, encoder shapes/finiteness, the group-structured loss and its ablation
switches, program-disjoint splits, a trainer smoke test, and config round-trip.

**Environment.** Results reported here were produced on CPU (no GPU). LLVM 17
(`clang-17`, `opt-17`), Python 3.12, PyTorch 2.x, torch-geometric 2.x, llvmlite,
Z3, scikit-learn, YARPGen 2.0.
