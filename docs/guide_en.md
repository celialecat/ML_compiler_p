# Guide: understanding compilers, ML, and this project

This document is written for someone who has never heard of compilers. It explains, step by step, what a compiler is, why we want to improve it with machine learning, how this project works, and how to read its test results.

---

## Table of contents

1. [What is a compiler?](#1-what-is-a-compiler)
2. [How does a compiler work?](#2-how-does-a-compiler-work)
3. [The problem: optimization decisions](#3-the-problem-optimization-decisions)
4. [Why use machine learning?](#4-why-use-machine-learning)
5. [JEPA-COMPILER: how a neural network "understands" code](#5-jepa-compiler-how-a-neural-network-understands-code)
6. [What this project improves over JEPA](#6-what-this-project-improves-over-jepa)
7. [How this project works](#7-how-this-project-works)
8. [How it differs from other approaches](#8-how-it-differs-from-other-approaches)
9. [Tests and how to read the results](#9-tests-and-how-to-read-the-results)
10. [Glossary](#10-glossary)

---

## 1. What is a compiler?

When you write a computer program, you write it in a **programming language** that humans can understand (C, Python, Java...). But the computer does not understand that language directly. It only understands sequences of 0s and 1s -- **machine code**.

A **compiler** is a program that translates human-written code into machine code that the computer can execute.

```
Source code (readable by humans)
        |
        v
   [COMPILER]
        |
        v
Machine code (executable by the computer)
```

**Analogy**: a compiler is like a translator who translates a book from French to Chinese. The book stays the same (same story, same ideas), but it is written in a different language. The compiler does the same: it translates a program written in C into the computer's "language", without changing what the program does.

### Concrete examples

When you write in C:

```c
int add(int a, int b) {
    return a + b;
}
```

The compiler transforms this into machine instructions like:

```
ADD R0, R1, R2    (add registers R1 and R2, store the result in R0)
RET               (return the result)
```

The most widely used compilers today are **GCC** and **Clang/LLVM** (both free and open source).

---

## 2. How does a compiler work?

A compiler doesn't translate everything in one go. It proceeds in several stages:

```
Source code (C, C++, Rust...)
        |
        v
  1. ANALYSIS          -- Understands the code structure
        |
        v
  2. INTERMEDIATE      -- Translates into intermediate language (IR)
     REPRESENTATION
        |
        v
  3. OPTIMIZATION      -- Improves the code without changing what it does
        |
        v
  4. CODE              -- Translates into final machine code
     GENERATION
```

### Stage 1: Analysis

The compiler reads the source code and verifies that it is syntactically correct (like a spell checker).

### Stage 2: Intermediate Representation (IR)

The compiler translates the code into an **intermediate language** (IR) -- a simplified internal form that is neither source code nor machine code, but something in between. It's like a "working draft" of the program.

LLVM's IR looks like this:

```llvm
define i32 @add(i32 %a, i32 %b) {
  %result = add i32 %a, %b
  ret i32 %result
}
```

Why this step? Because by working on the IR, the compiler can optimize code the same way regardless of the source language (C, C++, Rust) or the target machine (Intel, ARM, etc.).

### Stage 3: Optimization

This is the most important step for us. The compiler applies dozens of **optimization passes** -- transformations that improve the code:

| Optimization | What it does | Example |
|---|---|---|
| **Dead code elimination** | Removes code that does nothing useful | `x = 5; x = 10;` -> the first line is useless |
| **Constant propagation** | Replaces variables with their known values | `x = 3; y = x + 1;` -> `y = 4;` |
| **Algebraic simplification** | Simplifies computations | `a * 2` -> `a + a` (or `a << 1`, a bit shift) |
| **Inlining** | Copies the body of a small function to the call site | Avoids the cost of a function call |
| **Loop unrolling** | Repeats the loop body multiple times | Reduces the number of comparisons and jumps |

These optimizations **never** change what the program does (the results are identical). They only change **how** it does it, to make it faster or use less memory.

### Stage 4: Code generation

The compiler translates the optimized IR into machine code specific to the target computer (x86 for Intel/AMD, ARM for phones, etc.).

---

## 3. The problem: optimization decisions

Applying optimizations is not straightforward. The compiler must make **hundreds of decisions**:

- Should this function be inlined? (if it's small, yes; if it's large, it might slow things down by filling the processor cache)
- Should this loop be unrolled? If so, how many times?
- In what **order** should passes be applied? (order matters: if you inline first, constant propagation may simplify more things afterward)

Today, these decisions are made by **hand-written rules** (heuristics):

```
IF the function has fewer than 100 instructions:
    inline it
OTHERWISE:
    don't inline it
```

The problem with these rules:

1. **They are frozen.** The threshold of 100 is an "average" compromise -- it works well in general but not for your specific program.
2. **They don't see interactions.** Inlining function A could make loop B optimizable, but the inlining rule doesn't know that.
3. **They are impossible to maintain.** With dozens of different processors (Intel, AMD, ARM, GPU...), you would need different rules for each target.

---

## 4. Why use machine learning?

The idea is to **replace hand-written rules with trained models** based on millions of programs. An ML model can:

- **See the whole program** (not just the function being optimized)
- **Adapt** to the specific program (instead of applying a fixed threshold)
- **Learn complex patterns** that humans wouldn't have formulated

### Analogy

Imagine a chef who needs to season a dish. The "heuristic" approach would be:

> "Always add 5g of salt per liter."

The ML approach would be:

> "Taste the dish, analyze the ingredients, and adjust the seasoning based on this specific dish."

### What ML can improve in a compiler

| Decision | Current heuristic | With ML |
|---|---|---|
| **Inlining** | Fixed size threshold (100 instructions) | Predict the actual benefit for this specific context |
| **Pass ordering** | Fixed hard-coded order | Search for the best order for this program |
| **Loop unrolling** | Fixed factor (4x) | Predict the optimal factor based on data size and cache |
| **Vectorization** | Rules based on loop shape | Detect non-obvious patterns |

### Why it's economically important

If an ML compiler produces code that is **5% faster**:

- For a data center spending 1 billion on servers, that's **50 million in savings** per year
- Fewer servers = less electricity = fewer CO2 emissions
- For a phone, it means better battery life

Companies like Google (with MLGO) and Meta are already working on these approaches.

---

## 5. JEPA-COMPILER: how a neural network "understands" code

Before you can optimize code with ML, the machine must first **understand** the code. That's the problem JEPA-COMPILER (https://github.com/samirobbinsss/JEPA-COMPILER) solves: learning to **represent** a program as a numerical vector.

### Transforming code into a graph

A human reads code line by line. A neural network cannot do that directly. It needs a structured representation. JEPA-COMPILER uses **ProgramML**, which transforms code into a **graph** (a network of nodes and edges) with three types of connections:

```
                    C Program
                        |
                        v
              clang -O{0,1,2,3}
                        |
                        v
                    LLVM IR
                        |
                        v
               ProgramML Graph
               /       |       \
              /        |        \
    Control         Data         Calls
   (which block    (which       (which
   executes        variable     function
   after which)    is read/     calls
                   written      which)
                   where)
```

**Analogy**: imagine a city map.
- The **nodes** are buildings (each program instruction is a building)
- The **control edges** are roads (in what order you visit the buildings)
- The **data edges** are water pipes (what data flows between buildings)
- The **call edges** are phone lines (which building calls which other)

Each node carries a label: its **opcode** (the type of operation -- `add` for an addition, `br` for a branch, `ret` for a function return, etc.).

### The neural network: a 6-layer GNN

A **GNN** (Graph Neural Network) is a neural network specialized for graphs. It works by **message passing**: each node "talks" to its neighbors, and after several rounds of conversation, each node has absorbed information about its context.

```
JEPA-COMPILER GNN Architecture:

   Node "add"               Node "mul"
       |                       |
       v                       v
  [Embedding]             [Embedding]
  (transforms the          (transforms the
   word into a vector)      word into a vector)
       |                       |
       v                       v
  [+ Position]            [+ Position]
  (adds structural         (in/out degree
   information)             per edge type)
       |                       |
       +------- Layer 1 -------+  <-- message passing (3 edge types)
       +------- Layer 2 -------+  <-- each layer sees further in the graph
       +------- Layer 3 -------+
       +------- Layer 4 -------+
       +------- Layer 5 -------+
       +------- Layer 6 -------+
       |                       |
       v                       v
  [Pooling: mean + max]        |
  (summarize all nodes         |
   into a single vector)       |
       |
       v
  512-dimensional vector
       |
       v
  +----+----+
  |         |
  v         v
Head 1    Head 2
(z_sem)   (z_speed)
96 dim    32 dim
```

**In practice**:
1. Each node starts as an identifier (e.g., "add" = token #42)
2. The **embedding** transforms this identifier into a vector of 128 numbers
3. The **positional encoding** (StructuralPE) adds information about local structure: how many edges of each type arrive at and leave this node (log of in/out degree for control, data, and call edges)
4. The **6 GraphConv layers** pass messages between neighbors -- after 6 rounds, a node has information about nodes up to 6 edges away
5. **Pooling** (mean + max) combines all nodes into a single 512-dimensional vector that summarizes the entire program
6. Two **projection heads** (small MLPs) split this vector into `z_sem` (96 dim) and `z_speed` (32 dim)

### Factorization: semantics vs performance

The central idea of JEPA-COMPILER is to **split** the representation into two independent blocks:

```
z = [    z_sem (96 dim)    |  z_speed (32 dim)  ]
     what the code DOES       how it is OPTIMIZED
```

| Block | What it captures | Stays the same when... | Changes when... |
|---|---|---|---|
| **z_sem** | The *semantics* (what the program computes) | You optimize the same program (-O0 -> -O3) | You change the program |
| **z_speed** | The *optimization profile* (how optimized the code is) | You change the program | You change the optimization level |

**Analogy**: imagine describing a book with two ratings:
- **Content rating** (z_sem): "it's a detective novel set in Paris" -- this rating doesn't change if you translate the book into English
- **Style rating** (z_speed): "written in a concise style, short sentences" -- this rating would be the same for any book written in that style

The challenge is to force these two blocks to be **independent**: z_sem must contain no information about optimization, and z_speed must contain no information about the program.

### How training works: VICReg and the loss forces

Training is **100% self-supervised** (no human labels). The signal comes from the natural structure of the data: the same program compiled at 4 different levels (-O0, -O1, -O2, -O3).

The loss function combines **three independent forces**. It's a subtle balance, like a system of springs:

```
              FORCE 1: ATTRACTION (grouping)
              Pull views of the same group together

              Same program, different -O:
              O0 ------>  centroid  <------ O3
              O1 ------>     *     <------ O2
                    z_sem clusters by program

              Same -O, different programs:
              prog_A ---->  centroid  <---- prog_C
              prog_B ---->     *     <---- prog_D
                    z_speed clusters by -O level


              FORCE 2: ANTI-COLLAPSE (VICReg)
              Prevent the network from cheating

              Without this force, the network could
              put everyone at the same point
              (z_sem = [0,0,...,0] for everyone
              -> the attraction loss would be 0, but
              all information would be lost)

              VICReg prevents this with two mechanisms:

              a) Variance: each dimension MUST vary
                 dim 1: [0.3, -1.2, 0.8, ...] OK (std >= 1)
                 dim 2: [0.0, 0.0, 0.0, ...]  PENALIZED

              b) Covariance: dimensions must be
                 INDEPENDENT (decorrelated)
                 If dim1 and dim2 always move together,
                 they are redundant -> penalized


              FORCE 3: CROSS-DECORRELATION (repulsion)
              Force z_sem and z_speed to carry DIFFERENT information

              z_sem dim 1 -----X----- z_speed dim 1
              z_sem dim 2 -----X----- z_speed dim 2
              z_sem dim 3 -----X----- z_speed dim 3

              The cross-covariance between z_sem and z_speed
              must be zero: no dimension of z_sem should be
              correlated with any dimension of z_speed
```

**The complete formula**:
```
L = sem_weight * L_sem + speed_weight * L_speed + cross_weight * L_cross

where each L_block = sim * attraction_to_centroid
                   + std * hinge_variance
                   + cov * intra_block_decorrelation
```

The default coefficients are `sim=25, std=25, cov=1` (from the VICReg paper by Bardes, Ponce, and LeCun, 2022).

### The normalization bug: why it matters

An instructive story: the first version of JEPA-COMPILER produced embeddings that used only **3 out of 96 dimensions** (effective rank of z_sem = 2.97). Everything seemed collapsed.

The cause? A subtle **normalization** bug in the loss:

```python
# BUG: attraction SUMMED over dimensions (factor D = 96)
return ((z - centroids[group]) ** 2).sum(dim=1).mean()
#                                    ^^^^^
# -> effective attraction force = 25 * 96 = 2400

# FIX: attraction takes the MEAN over dimensions
return ((z - centroids[group]) ** 2).mean()
#                                    ^^^^^
# -> effective attraction force = 25 (as intended)
```

The problem: the attraction (force 1) was **96 times too strong** compared to the anti-collapse (force 2). The network did what it was told -- minimize attraction -- but by crushing everything onto 3 dimensions, it made the anti-collapse powerless.

After the fix (same data, same coefficients, just the normalization):

| | Before fix | After fix |
|---|---|---|
| **Effective rank of z_sem** (out of 96) | **2.97** | **72.4** |
| Dimensions for 90% of variance | 2 | 48 |
| Cosine gap z_sem | 0.77 | 0.90 |

Lesson: in ML, **implementation details matter as much as architecture**. A forgotten multiplicative factor can ruin training.

### JEPA-COMPILER results

After the fix, on 400 test programs (ExeBench), the encoder produces clean disentanglement:

| Block | Metric | Value | Interpretation |
|---|---|---|---|
| **z_sem** | Cosine gap | **0.89** | z_sem identifies programs very well |
| **z_sem** | Silhouette by -O | **-0.004** | z_sem ignores the optimization level |
| **z_sem** | Effective rank (out of 96) | **72.4** | Uses its 96 dimensions well |
| **z_speed** | Cosine gap | **0.52** | z_speed separates optimization levels |
| **z_speed** | Silhouette by program | **-0.91** | z_speed ignores the program |

The factorization works, but z_speed only distinguishes **O0 vs {O1, O2, O3}** (a single axis, ~1 bit of information). This is a limitation of the data (clang produces nearly identical IR for O1/O2/O3 on isolated functions), not the model.

---

## 6. What this project improves over JEPA

JEPA-COMPILER is an **encoder**: it represents code but does not optimize it. Our project takes JEPA's ideas and completes them with the missing pieces.

### The JEPA problem: no inter-group repulsion

A problem identified in JEPA-COMPILER (finding #4 from `loss_review.md`) is that the loss only **pulls** views of the same group toward their centroid. There is no explicit force that **pushes** different groups apart.

```
What JEPA does (attraction only):

  Group A              Group B
  o   o                 o   o
   \ /                   \ /
    * (centroid A)       * (centroid B)

  Points converge toward their centroid,
  but nothing prevents the two centroids
  from overlapping!


What SHOULD happen (attraction + repulsion):

  Group A    <------>    Group B
  o   o      explicit    o   o
   \ /       repulsion     \ /
    *                        *

  Centroids are pushed apart from each other
  -> better separation
```

All inter-group separation in JEPA relies on VICReg's **covariance** term, which is an indirect mechanism. It's as if you hoped people would spread out in a room without ever telling them to move away from each other -- it works partially, but not optimally.

Our project addresses this problem in two ways:

1. **Formal verification**: instead of relying solely on the learned representation, we **mathematically prove** that optimizations preserve semantics. Even if z_sem fails to detect a change, Z3 will find it.

2. **Differential testing**: the second verification layer, through concrete execution, catches what neither z_sem nor Z3 would have seen.

### The 7 key improvements

```
JEPA-COMPILER (encoder only)              This project (complete pipeline)
================================           ================================

1. GNN encoder -> z_sem, z_speed     ---> IR feature encoder (14D)
   (represents the code)                  + cost model (predicts if optimized)

2. No optimizer                      ---> Pass proposer (O1-O3,
   (a thermometer without a motor)        random, hill-climbing)

3. No verification                   ---> Z3 Translation Validation
   (trusts the model)                     (mathematical proof)

4. No tests                          ---> YARPGen differential testing
   (hopes it's correct)                   (concrete execution)

5. Attraction only                   ---> Propose-then-verify:
   (no explicit repulsion)                the verifier REJECTS
                                          bad optimizations

6. Limited z_speed signal            ---> Real pass sequences
   (~1 bit: O0 vs optimized)              applied to the IR

7. No closed loop                    ---> Complete loop:
   (isolated encoder)                     propose -> verify -> accept
                                          -> measure -> repeat
```

### What JEPA brings to this project

This project is not a replacement for JEPA -- it draws inspiration from it and completes it:

- **The factorization idea** (z_sem vs z_speed) is the conceptual foundation: separating what the code does from how it is optimized
- **The GNN architecture on ProgramML** shows how to represent code as a graph
- **VICReg** shows how to train without labels while avoiding collapse
- **The normalization bug** is a crucial lesson about the importance of implementation details
- **The O2 ~= O3 gate** shows that whole programs (not just isolated functions) are needed to distinguish advanced optimization levels

---

## 7. How this project works

This project implements a **compiler optimizer with formal verification**. Here is how it works, step by step.

> The figures below are generated by `scripts/generate_figures.py` from the project's actual test data. Run `python scripts/generate_figures.py` to regenerate them.

### Overall architecture

```
C Program (written by a human)
        |
        v
  clang -O0          (compilation without optimization)
        |
        v
  Reference IR       (the program in intermediate form, unoptimized)
        |
        v
  [PROPOSER]          (proposes optimization sequences)
  |   |   |
  v   v   v
  Sequence 1   Sequence 2   Sequence 3 ...
  (instcombine, (mem2reg,     (gvn, sccp,
   simplifycfg)  inline, dce)  licm, dce)
        |
        v
  [VERIFIER]          (verifies that each optimization is CORRECT)
        |
       / \
      /   \
     v     v
  ACCEPT   REJECT
  (correct) (incorrect, keep the original code)
```

### The three main components

#### 1. The Proposer (src/optimizer/)

The proposer generates **optimization pass sequences** to test. It proposes:

- Standard sequences (equivalent to clang's `-O1`, `-O2`, `-O3`)
- Random sequences (new combinations of passes)
- Mutated sequences (take the best sequence found and slightly modify it)

This is a **hill climbing** search approach: start with a random sequence, mutate it, keep the mutation if it's better, and repeat.

#### How optimizations transform the code (IR)

The chart below shows how IR metrics change at each optimization level. We can clearly see that `-O1` drastically reduces the number of instructions and memory allocations compared to `-O0`, and that `-O2`/`-O3` bring additional reductions:

![IR Features by optimization level](figures/ir_features_by_opt_level.png)

**How to read this chart:** each group of 4 bars represents a test program. Blue bars (`-O0`) are always the tallest (unoptimized code = more instructions, more allocations). Green/orange/red bars show the reduction brought by each optimization level.

#### Code size reduction

![IR size reduction](figures/ir_size_reduction.png)

**How to read this chart:** each bar represents the percentage of instructions removed compared to `-O0`. For example, `bitwise` goes from 47 instructions (`-O0`) to 7 (`-O1`), a reduction of ~85%.

#### 2. The Verifier (src/verifier/)

This is the heart of the project. Before accepting an optimization, we **prove** it is correct using two independent methods:

**Method 1: Mathematical proof (Z3 Translation Validation)**

We use an **SMT solver** (Z3, developed by Microsoft) to mathematically prove that the optimized program computes exactly the same thing as the original program.

How it works:
1. Translate the original IR into a mathematical formula: `f(a) = a + 1`
2. Translate the optimized IR into a mathematical formula: `g(a) = a + 1`
3. Ask Z3: "is there a value of `a` for which `f(a) != g(a)`?"
4. If Z3 answers "no, no value gives a different result", it is **proven** correct
5. If Z3 finds a value (a **counterexample**), the optimization is **incorrect**

This is a **real mathematical proof**, not just a test. If Z3 says it's equivalent, it's equivalent for **all** possible inputs (even the billions of billions we would never have tested).

**Method 2: Differential testing (YARPGen)**

We compile the original program and the optimized program, run them with the same inputs, and verify that the outputs are identical.

YARPGen is a tool (developed by Intel) that automatically generates random C programs **without undefined behavior** -- meaning programs whose results are guaranteed to be the same regardless of the compiler.

```
Original program (compiled without optimization) --inputs--> outputs_ref
Optimized program (compiled with our passes)     --inputs--> outputs_test

outputs_ref == outputs_test?  YES -> OK   NO -> BUG!
```

#### 3. The Encoder (src/encoder/)

The encoder analyzes the **structure** of the IR (intermediate code) and summarizes it into a vector of 14 numbers:

- Total number of instructions
- Number of basic blocks (code sections without branches)
- Number of memory allocations
- Number of memory loads/stores
- Etc.

These numbers allow **predicting** whether a program is optimized or not, and measuring the effect of an optimization.

### The complete pipeline

When you run the verification, here is what happens:

```
STEP 1: Propose-then-Verify
  For each test program:
    For each pass sequence:
      1. Compile the program without optimization -> base IR
      2. Apply the optimization passes -> optimized IR
      3. Verify with Z3 (mathematical proof)
      4. Verify with differential tests (concrete execution)
      5. If both methods say "correct" -> ACCEPT
         Otherwise -> REJECT

STEP 2: Random YARPGen tests
  1. Generate 20 random C programs
  2. Compile each at -O0 (no optimization) and -O2 (optimized)
  3. Execute both versions
  4. Compare outputs -> must be identical

STEP 3: Z3 formal proofs
  For each program:
    Compare IR at different optimization levels
    Z3 tries to prove equivalence
```

---

## 8. How it differs from other approaches

### Existing systems

| System | Who made it | What it does | Limitation |
|---|---|---|---|
| **MLGO** | Google | Uses RL (reinforcement learning) to decide whether to inline a function | Only covers inlining and register allocation |
| **CompilerGym** | Meta | An environment for training RL agents to optimize | It's a framework, not an optimizer |
| **LLM Compiler** | Meta | A large language model trained on assembly | Black box, no formal verification |
| **CompCert** | Inria (France) | A C compiler whose correctness is mathematically proven in Coq | Extremely slow to develop (100,000 lines of proofs), no ML-guided optimization |
| **Alive2** | University of Utah | Verifies that LLVM optimizations are correct | Verification tool only, no optimization |

### What this project brings

**1. "Propose-then-verify" architecture**

This is the fundamental difference. Existing ML systems (MLGO, LLM Compiler) trust the model: if the model says "inline this function", it gets inlined without verification.

Our approach is different: the ML model can propose **anything** (even incorrect optimizations), because we verify every proposal before accepting it. Safety does not depend on the model but on the **verifier**.

```
Traditional systems:
  ML model -> decision -> apply it (we trust it)

Our approach:
  ML model -> proposal -> VERIFIER -> accept OR reject
                              |
                     (independent safeguard)
```

It's safer: even if the ML model is wrong, the verifier will stop it.

**2. Double verification (belt AND suspenders)**

We don't settle for a single verification method. We combine two:
- **Z3**: mathematical proof (exhaustive but limited to simple programs)
- **Differential tests**: concrete execution (works on all programs but only tests a finite number of inputs)

If both methods agree, we have very high confidence. If either says "incorrect", we reject.

**3. Iterative guided search**

Instead of testing pass sequences at random, the project uses a **hill climbing** search:
1. Start with a random sequence
2. Mutate it (add/remove/modify passes)
3. Verify the mutation
4. If it's better, keep it as the new baseline
5. Repeat

This allows finding optimization sequences that no one would have written by hand.

---

## 9. Tests and how to read the results

When you run the verification pipeline, you get three sets of results. Here is how to interpret them.

### Results overview

![Verification results](figures/verification_results.png)

**How to read this chart:** three panels, one per verification stage. Stage 1 shows 49/49 pass sequences accepted (none rejected). Stage 2 shows 0 failures out of 16 YARPGen tests (4 skipped = linker errors, not bugs). Stage 3 shows the distribution of Z3 proofs: 21 proved, 0 disproved, 14 unknown.

Here is the detail for each stage:

### Stage 1: Propose-then-Verify

```
Stage 1 (Propose-then-Verify): 49/49 accepted
```

**What this means:**
- We tested 7 different programs with 7 pass sequences each = 49 combinations
- **49/49 accepted** means all 49 proposed optimizations were verified correct
- For each combination, you see: `verify=z3-tv:True+diff-test:True` -- both verification methods (Z3 and differential tests) confirm correctness

**What would a failure mean?**
- `REJECTED` would mean that the optimization changed the program's behavior -- it's a bug in the pass sequence, not in our tool (our tool **correctly detected** the problem)

### Stage 2: YARPGen

```
Stage 2 (YARPGen): 16/20 passed, 0 failed, 4 skipped
```

**What this means:**
- We generated 20 random C programs with YARPGen
- **16 passed**: for 16 programs, the optimized version produces exactly the same result as the unoptimized version
- **0 failed**: **no** program produced a different result -- this is the most important number
- **4 skipped**: 4 programs could not be compiled due to linker errors (missing math functions in YARPGen-generated code) -- this is not a bug in our tool, it's a YARPGen limitation

**What would a failure mean?**
- `FAILED` would mean an optimized program produces a different result from the original -- that would be a **real bug** in the compiler. This is exactly the kind of bug that Csmith (a tool similar to YARPGen) has found hundreds of times in GCC and LLVM.

### Stage 3: Z3 Translation Validation

```
Stage 3 (Translation Valid.): 21 proved, 0 disproved, 14 unknown
```

**What this means:**

- **21 proved**: Z3 has mathematically proven that the optimized IR is equivalent to the original IR. This is a **formal proof** -- it means that for **all possible inputs** (billions of billions), the two versions will always produce the same result. This is the strongest level of guarantee that exists in computer science.

- **0 disproved**: Z3 found **no** counterexample. This is the most important number: if it were different from 0, it would mean that an optimization changed the program's behavior.

- **14 unknown**: Z3 could not reach a conclusion. This is normal and expected. Here's why:

  These 14 cases are all comparisons between very different optimization levels (for example `-O0` vs `-O2`). When clang aggressively optimizes a program, it completely restructures the code: it renames internal variables, reorganizes blocks, removes intermediate steps. The optimized code is so different from the original that Z3 can no longer compare them directly (variables are named `%22, %23` in one case and `%0, %1` in the other -- Z3 doesn't know they are the same).

  Our tool detects this case (it checks that the variable sets are "disjoint") and returns `UNKNOWN` instead of giving a false result. This is **correct and conservative** behavior: when we can't prove, we don't pretend.

  When variables match (same optimization pass applied manually), Z3 systematically proves equivalence -- hence the 21 proofs.

### Unit tests

```
Unit tests: 12/12 passed
```

12 automated tests that verify the proper functioning of each component individually:

- `test_algebraic_equivalence`: verifies that Z3 proves `a * 2 == a + a` (a mathematical identity)
- `test_different_computation_disproves`: verifies that Z3 **rejects** `a + 1 != a + 2` (two different computations)
- `test_module_pass_wrapping`: verifies that passes are correctly formatted for LLVM 17
- Etc.

### Cost model: is the optimization detected?

The cost model predicts whether a program is optimized or not, based on its IR features:

![Cost model scores](figures/cost_model_scores.png)

**How to read this chart:** blue bars (`-O0`) have a score close to 0 (= unoptimized), orange bars (`-O2`) have a score above 0.5 (= optimized). The dashed yellow line is the decision boundary. The model correctly detects optimization for 6/7 programs (the 7th, `nested_loops`, has an O2 score of 0.42 just below the threshold because it remains complex even after optimization).

### Feature space visualization (PCA)

The figure below projects the IR feature vectors (14 dimensions) into 2D using PCA (Principal Component Analysis). This is the analogue of the z_sem/z_speed disentanglement figure from JEPA-COMPILER:

![PCA disentanglement](figures/feature_pca_disentanglement.png)

**How to read this chart:**
- **Left** (colored by program): each program forms a distinct cluster. The 4 points of the same program (its 4 versions -O0 to -O3) are connected by lines. We can see that `-O0` (upper left) is far from `-O2`/`-O3` (lower right), confirming that optimization profoundly transforms the code structure.
- **Right** (colored by optimization level): blue circles (`-O0`) are separated from other levels, showing that the feature space captures the difference between optimized and unoptimized code well. Orange diamonds (`-O2`) and red triangles (`-O3`) often overlap, confirming that these two levels produce nearly identical IR.

### Adversarial tests

We also verified that the system correctly detects errors (not just that it accepts correct cases):

| Test | What we verify | Result |
|---|---|---|
| `a + 1` vs `a + 2` | The verifier **must** reject this transformation | Rejected with counterexample |
| `a * 2` vs `a << 1` | The verifier **must** prove this equivalence (it's algebraically true) | Formally proved |

These tests are essential: they prove that the verifier doesn't just blindly accept everything.

### Summary: how to know if everything is fine

| Metric | Healthy sign | Problem sign |
|---|---|---|
| Stage 1: accepted | As high as possible | A "REJECTED" is not a bug in the tool -- it's the tool doing its job by rejecting a bad optimization |
| Stage 2: failed | **Must be 0** | Any number > 0 is a real bug |
| Stage 3: disproved | **Must be 0** | Any number > 0 means an optimization changes the program's behavior |
| Stage 3: unknown | Normal (see explanation above) | Don't worry |
| Unit tests | 12/12 | Any failure indicates a problem in a component |

---

## 10. Glossary

| Term | Definition |
|---|---|
| **Compiler** | A program that translates source code into executable machine code |
| **IR (Intermediate Representation)** | An intermediate representation of the program, between source code and machine code |
| **LLVM** | Open source compiler infrastructure used by clang, Rust, Swift, etc. |
| **Optimization pass** | A specific transformation applied to code to improve it (e.g., remove dead code, inline a function) |
| **Heuristic** | A hand-written rule for making a decision (e.g., "inline if < 100 instructions") |
| **Machine Learning (ML)** | An approach where a model learns from data instead of using hand-written rules |
| **SMT Solver (Z3)** | A program that solves logical problems; used here to prove that two programs are equivalent |
| **Translation Validation (TV)** | A technique that verifies that a program transformation preserves its behavior |
| **YARPGen** | A tool that generates random C programs without undefined behavior, used for testing compilers |
| **Propose-then-verify** | An architecture where an ML model proposes optimizations, and an independent verifier accepts or rejects them |
| **Inlining** | Replacing a function call with the function body (avoids the cost of the call) |
| **Dead Code Elimination (DCE)** | Removing code that is never executed or whose result is never used |
| **Counterexample** | An input value for which two programs produce different results (proof of incorrectness) |
| **Hill climbing** | A search method: start with a solution, modify it, keep the modification if it's better |
| **Formal proof** | A mathematical demonstration (not just a test) that a property holds for all possible inputs |
| **GNN (Graph Neural Network)** | A neural network specialized for processing graph-structured data (nodes + edges) |
| **VICReg** | A self-supervised training method (Bardes, Ponce, LeCun 2022) that prevents representation collapse through three terms: variance, invariance, covariance |
| **Embedding** | A representation of an object (word, program, image) as a vector of numbers, usable by a neural network |
| **Disentanglement / Factorization** | Separating a representation into independent sub-parts, each capturing a different aspect of the represented object |
| **ProgramML** | A standard format for representing compiled code (IR) as a graph with 3 edge types: control, data, calls |
| **Centroid** | The mean point of a group of vectors; each member of the group is "attracted" toward this mean point |
