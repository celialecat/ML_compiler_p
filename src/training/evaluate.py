"""Representation-quality evaluation for a trained encoder.

All metrics are computed on held-out (program-disjoint) splits and report
*real* numbers. The evaluation targets the central claims of the factorized
latent space:

- **z_sem** should encode program identity / structure and be **invariant** to
  the optimization level.
- **z_opt** should encode the optimization level and be **invariant** to the
  program.

We quantify this with:

- **Linear probing** (logistic regression fit on train embeddings, scored on
  test embeddings): family-from-z_sem and optlevel-from-z_{sem,opt}. A good
  factorization yields high family-from-z_sem, high optlevel-from-z_opt, and
  *low* optlevel-from-z_sem (invariance).
- **kNN retrieval**: does a graph's nearest neighbour in z_sem share its
  program / family? (recall@1, recall@5).
- **Clustering**: silhouette of z_sem w.r.t. family labels; ARI of KMeans
  (k = #families) vs family labels.
- **Disentanglement gap**: optlevel accuracy from z_opt minus from z_sem.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.encoder_v2.gnn_encoder import GraphGPSEncoder
from .data import GraphCorpus


def load_family_map(manifest_path: str) -> dict[int, str]:
    p = Path(manifest_path)
    if not p.exists():
        return {}
    entries = json.loads(p.read_text())
    return {int(e["id"]): e["family"] for e in entries}


@torch.no_grad()
def extract_embeddings(encoder: GraphGPSEncoder, corpus: GraphCorpus,
                       device: torch.device, family_map: dict[int, str] | None = None
                       ) -> dict[str, np.ndarray]:
    """Encode every graph in a corpus; return embedding matrices + labels."""
    encoder.eval()
    zs, zsem, zopt, zmem, progs, opts, fams = [], [], [], [], [], [], []
    family_map = family_map or {}
    fam_to_id: dict[str, int] = {}
    # one graph at a time keeps memory flat and avoids cross-graph attention
    from torch_geometric.data import Batch
    for d in corpus.graphs:
        batch = Batch.from_data_list([d]).to(device)
        out = encoder(batch)
        zs.append(out["z"].cpu().numpy()[0])
        zsem.append(out["z_sem"].cpu().numpy()[0])
        zopt.append(out["z_opt"].cpu().numpy()[0])
        zmem.append(out["z_mem"].cpu().numpy()[0])
        pid = int(d.program_id)
        progs.append(pid)
        opts.append(int(d.opt_level))
        fam = family_map.get(pid, "unknown")
        if fam not in fam_to_id:
            fam_to_id[fam] = len(fam_to_id)
        fams.append(fam_to_id[fam])
    return {
        "z": np.array(zs), "z_sem": np.array(zsem),
        "z_opt": np.array(zopt), "z_mem": np.array(zmem),
        "program": np.array(progs), "opt_level": np.array(opts),
        "family": np.array(fams), "fam_to_id": fam_to_id,
    }


def _probe(train_x, train_y, test_x, test_y) -> float:
    """Linear (logistic-regression) probe accuracy, with standardization."""
    if len(set(train_y)) < 2:
        return float("nan")
    scaler = StandardScaler().fit(train_x)
    clf = LogisticRegression(max_iter=2000, C=1.0)
    clf.fit(scaler.transform(train_x), train_y)
    return float(clf.score(scaler.transform(test_x), test_y))


def _knn_recall(z: np.ndarray, labels: np.ndarray, ks=(1, 5)) -> dict[str, float]:
    """Fraction of queries whose top-k neighbours include a same-label item."""
    # cosine similarity
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
    sim = zn @ zn.T
    np.fill_diagonal(sim, -np.inf)
    out = {}
    for k in ks:
        idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
        hit = (labels[idx] == labels[:, None]).any(axis=1)
        out[f"recall@{k}"] = float(hit.mean())
    return out


def evaluate_representation(
    encoder: GraphGPSEncoder,
    train_corpus: GraphCorpus,
    test_corpus: GraphCorpus,
    device: torch.device,
    manifest_path: str = "data/corpus/manifest.json",
) -> dict:
    fam_map = load_family_map(manifest_path)
    tr = extract_embeddings(encoder, train_corpus, device, fam_map)
    te = extract_embeddings(encoder, test_corpus, device, fam_map)

    results: dict[str, float] = {}

    # --- Linear probes (fit on train embeddings, score on test) ---
    results["probe_family_from_zsem"] = _probe(
        tr["z_sem"], tr["family"], te["z_sem"], te["family"])
    results["probe_family_from_zopt"] = _probe(
        tr["z_opt"], tr["family"], te["z_opt"], te["family"])
    results["probe_optlevel_from_zsem"] = _probe(
        tr["z_sem"], tr["opt_level"], te["z_sem"], te["opt_level"])
    results["probe_optlevel_from_zopt"] = _probe(
        tr["z_opt"], tr["opt_level"], te["z_opt"], te["opt_level"])
    results["probe_optlevel_from_zfull"] = _probe(
        tr["z"], tr["opt_level"], te["z"], te["opt_level"])

    # disentanglement gaps (higher = better separation of the two factors)
    results["disent_optlevel_gap"] = (
        results["probe_optlevel_from_zopt"] - results["probe_optlevel_from_zsem"])
    results["disent_family_gap"] = (
        results["probe_family_from_zsem"] - results["probe_family_from_zopt"])

    # --- kNN retrieval on the test split (z_sem) ---
    for name, lab in (("program", te["program"]), ("family", te["family"])):
        rec = _knn_recall(te["z_sem"], lab)
        for k, v in rec.items():
            results[f"knn_zsem_{name}_{k}"] = v

    # --- Clustering quality of z_sem w.r.t. family ---
    n_fam = len(set(te["family"]))
    if n_fam >= 2 and len(te["z_sem"]) > n_fam:
        try:
            results["silhouette_zsem_family"] = float(
                silhouette_score(te["z_sem"], te["family"]))
            km = KMeans(n_clusters=n_fam, n_init=10, random_state=0).fit(te["z_sem"])
            results["ari_zsem_family"] = float(
                adjusted_rand_score(te["family"], km.labels_))
        except Exception as e:  # pragma: no cover
            results["clustering_error"] = str(e)

    # majority-class baselines for context
    def majority(y):
        _, counts = np.unique(y, return_counts=True)
        return float(counts.max() / counts.sum())
    results["baseline_family_majority"] = majority(te["family"])
    results["baseline_optlevel_majority"] = majority(te["opt_level"])

    return results
