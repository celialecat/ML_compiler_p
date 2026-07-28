# Reviewer-mode self-critique

We review the manuscript as three independent reviewers from different
communities, then estimate acceptance probabilities and give a prioritized
roadmap. The critique is grounded in the **actually measured** results
(800-program corpus, CPU-trained encoder, verification metrics), not aspirational
claims. The headline tension is the same across all three reviews: the *idea*
(verified learning for compilers) and the *engineering* are solid and honest, but
the *empirical scope* (small synthetic corpus, no runtime speedups, partial
disentanglement) is below the bar of a top-tier venue.

---

## Reviewer A — Programming Languages / PLDI

**Summary of contribution.** A propose-then-verify compiler-optimization framework
where a learned proposer is gated by SMT translation validation plus differential
testing, so learning can never affect correctness (modulo verifier soundness).

**Strengths.**
- The central principle ("learning proposes, verification guarantees correctness")
  is well-motivated and the right framing for a PL audience.
- The verifier is empirically sound on the supported subset: 15/15 deliberately
  incorrect transformations rejected, 0/280 false rejections on valid passes.
- Honest delineation of the verifier's supported fragment (straight-line integer
  IR) and explicit UNKNOWN behaviour outside it.

**Weaknesses.**
- The verifier is a prototype: no loops, memory, floats, or undef/poison. For PLDI
  this is the crux, and it is exactly the hard part. Alive2 is named as the
  replacement but not integrated.
- "Translation validation" over an integer subset is decades-old; the novelty is
  the coupling with learning, not the verifier itself.
- No evaluation of how often the *learned* proposer produces transformations that
  are *provable* (verifier coverage on model proposals), because the proposer used
  in experiments is heuristic.

**Missing experiments.** Alive2 integration with coverage numbers on real
functions; verifier behaviour on loop/memory transformations; case studies where
verification rejects a *learned* (not synthetic) miscompilation.

**Possible rejection reasons.** "The verification component, which is the paper's
correctness backbone, is a toy; the interesting cases are out of scope."

**Suggested improvements.** Integrate Alive2; report provable-fraction of model
proposals; add a loop/memory case study.

---

## Reviewer B — Machine Learning / NeurIPS / ICLR

**Summary.** A group-structured factorized JEPA objective for LLVM IR program
graphs, with a novel inter-centroid repulsion term, trained self-supervised across
optimization levels.

**Strengths.**
- The group-structured invariance is a clean, correct generalization of pairwise
  VICReg to >2 views per anchor (Lemma A.5.1), with a Fisher-style argument
  (A.5.2) for why repulsion targets between-class scatter that variance alone does
  not.
- Measured representation quality is non-trivial and on held-out programs: family
  linear probe 88.5% (16.7% chance), kNN family recall@1 95.2%, ARI 0.71.
- Refreshingly honest negative result: partial disentanglement (opt-level still
  57.5%-decodable from z_sem) is reported, not hidden.

**Weaknesses.**
- Corpus is tiny and synthetic (800 procedurally-generated programs, 8 families).
  The family-classification task may be easy; high probe accuracy could reflect
  surface structure rather than deep semantics.
- Single seed; no confidence intervals on the learning metrics.
- The repulsion/factorization benefit must be demonstrated by the ablation, not the
  theory alone — the ablation table (§8.5) is the load-bearing evidence and must
  show a real, consistent gap.
- No comparison to an obvious baseline (e.g., supervised GNN trained directly on
  family/opt-level, or a non-factorized JEPA), beyond the internal ablations.

**Missing experiments.** Multi-seed CIs; a real-code corpus (AnghaBench/ExeBench);
transfer to a downstream task (pass or speedup prediction); comparison to
supervised and contrastive (SimCLR/Barlow) baselines.

**Possible rejection reasons.** "Synthetic data + no downstream task + single seed
= insufficient evidence that the representation is useful, regardless of the clean
objective."

**Suggested improvements.** Train on real code; add a downstream transfer
experiment; multi-seed; baseline comparisons.

---

## Reviewer C — Systems / MLSys

**Summary.** An end-to-end pipeline (IR → graph → GNN → factorized latent →
propose-then-verify) with latency/scalability/memory characterization.

**Strengths.**
- Full reproducible pipeline with config round-trip, seeds, program-disjoint
  splits, and scripts for every stage.
- System costs are measured: model 1.26M params (5 MB), training 557 s/80 epochs on
  CPU, verifier ~163 ms/candidate (~13× compile), inference/scalability in §8.7.
- The propose-then-verify loop is trivially parallel across candidates — a good
  systems property.

**Weaknesses.**
- The decisive systems metric — **runtime speedup of generated binaries** — is
  absent. MLSys reviewers will expect it.
- CPU-only training; no throughput numbers at scale; O(N²) attention untested on
  real (large) functions.
- No comparison to MLGO/CompilerGym on a shared task (acknowledged as not
  reproducible here, but it weakens the systems story).

**Missing experiments.** Runtime speedup on a real benchmark suite (LLVM
test-suite / SPEC via CompilerGym); scaling to large functions; GPU training
throughput; head-to-head with a reproducible learned-compiler baseline.

**Possible rejection reasons.** "No end-to-end performance result; the system is
demonstrated to be correct and to learn structure, but not to make code faster."

**Suggested improvements.** Add a runtime-speedup study; integrate CompilerGym for
a baseline; report large-function scaling.

---

## Estimated acceptance probability (current manuscript, as-is)

These are honest self-estimates for the paper **in its present empirical scope**
(small synthetic corpus, measured representation + verification results, no
speedups). They are low by design — the work is a strong foundation, not yet a
top-tier empirical paper.

| Venue | Estimate | Rationale |
|---|---:|---|
| NeurIPS | 5–10% | Clean objective + honest results, but synthetic data, single seed, no downstream task. |
| ICLR | 5–12% | Similar; ICLR slightly more tolerant of representation-only papers with a strong story. |
| MLSys | 3–8% | No runtime speedup is close to disqualifying for MLSys. |
| CGO | 5–10% | Values verification, but wants real LLVM impact / speedups. |
| PLDI | 2–6% | Verifier prototype (no loops/memory/Alive2) is the weak point for a PL audience. |

A workshop (e.g., ML for Systems, CC) is the realistic near-term target.

---

## Prioritized roadmap to a competitive top-tier submission

Ordered by expected impact per unit effort.

1. **Real-code corpus (highest impact).** Pretrain on AnghaBench/ExeBench
   (10⁵–10⁶ functions). Replaces the synthetic-data objection that every reviewer
   raised. Re-run the full evaluation.
2. **Downstream transfer task.** Use `z` for pass-prediction and/or
   speedup-prediction with a small supervised head; report transfer vs. from-scratch
   and vs. handcrafted-feature baselines. Turns "captures structure" into "is
   useful."
3. **Runtime speedup study (MLSys/CGO gate).** Integrate CompilerGym; measure
   binary runtime/codesize on the LLVM test-suite, with confidence intervals.
4. **Alive2 integration (PLDI gate).** Replace the integer-subset SMT verifier;
   report provable-fraction of *learned* proposals on real functions incl.
   loops/memory.
5. **Statistical rigor.** ≥5 seeds, confidence intervals, significance tests on all
   learning metrics; baseline comparisons (supervised GNN, SimCLR, Barlow Twins,
   non-factorized JEPA).
6. **Scale + efficiency.** GPU training; sparse/linear attention for large
   functions; report scaling curves to thousands of nodes.
7. **Learned proposer.** Replace heuristic pass templates with an RL/latent-planning
   proposer using `z` as state; this is the path to actual optimization gains.
8. **Ablation completeness.** Extend §8.5 with predictor variants (MLP vs.
   cross-attention) and augmentation subsets.

**Bottom line.** The architecture, objective, and verification framing are sound
and the current results are honest and positive (semantics captured, verifier
sound). The gap to a top-tier *empirical* paper is data scale, a downstream/runtime
result, and a production-grade verifier — items 1–4 above.
