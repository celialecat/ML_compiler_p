"""JEPA training objective with VICReg and inter-centroid repulsion.

Implements an improved JEPA loss combining:
1. VICReg (Variance-Invariance-Covariance) for anti-collapse
2. Inter-centroid repulsion for better cluster separation
3. Cross-covariance disentanglement between z_sem and z_opt
4. Factored invariance targets (z_sem invariant to -O level,
   z_opt invariant to program identity)

Key improvement over standard JEPA: explicit repulsion force between
different programs' centroids, not just attraction within groups.

References:
- VICReg: Bardes, Ponce, LeCun (ICLR 2022)
- I-JEPA: Assran et al. (CVPR 2023)
- Barlow Twins: Zbontar et al. (ICML 2021)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter


class VICRegLoss(nn.Module):
    """Variance-Invariance-Covariance Regularization loss.

    Three terms:
    - Invariance: MSE between positive pairs (same program, different views)
    - Variance: hinge loss on per-dimension std (prevents collapse)
    - Covariance: decorrelation of embedding dimensions

    Args:
        inv_weight: Weight for invariance term (attraction).
        var_weight: Weight for variance term (anti-collapse).
        cov_weight: Weight for covariance term (decorrelation).
        var_target: Minimum std threshold for variance hinge.
    """

    def __init__(
        self,
        inv_weight: float = 25.0,
        var_weight: float = 25.0,
        cov_weight: float = 1.0,
        var_target: float = 1.0,
    ):
        super().__init__()
        self.inv_weight = inv_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.var_target = var_target

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute VICReg loss between two views.

        Args:
            z1: [B, D] embeddings from view 1
            z2: [B, D] embeddings from view 2

        Returns:
            Dict with 'loss', 'inv_loss', 'var_loss', 'cov_loss'
        """
        # Invariance: MSE between paired views (MEAN over dims, not SUM)
        inv_loss = F.mse_loss(z1, z2)

        # Variance: hinge on per-dimension std
        var_loss = self._variance_loss(z1) + self._variance_loss(z2)

        # Covariance: off-diagonal of covariance matrix
        cov_loss = self._covariance_loss(z1) + self._covariance_loss(z2)

        loss = (self.inv_weight * inv_loss +
                self.var_weight * var_loss +
                self.cov_weight * cov_loss)

        return {
            "loss": loss,
            "inv_loss": inv_loss,
            "var_loss": var_loss,
            "cov_loss": cov_loss,
        }

    def _variance_loss(self, z: torch.Tensor) -> torch.Tensor:
        """Hinge loss: std(z) should be >= var_target along each dim."""
        if z.size(0) < 2:
            return torch.tensor(0.0, device=z.device)
        std = z.std(dim=0)
        return F.relu(self.var_target - std).mean()

    def _covariance_loss(self, z: torch.Tensor) -> torch.Tensor:
        """Penalize off-diagonal elements of the covariance matrix."""
        N, D = z.shape
        z_centered = z - z.mean(dim=0)
        cov = (z_centered.T @ z_centered) / max(N - 1, 1)
        # Zero the diagonal and penalize off-diagonal
        off_diag = cov.pow(2)
        off_diag.fill_diagonal_(0.0)
        return off_diag.sum() / D


class InterCentroidRepulsion(nn.Module):
    """Repulsion loss between program centroids.

    Forces different programs' mean embeddings apart, complementing
    the attraction from VICReg invariance. Without repulsion, all
    clusters can collapse to the same point.

    Implements: maximize average pairwise distance between centroids,
    or equivalently minimize negative log-distance.
    """

    def __init__(self, margin: float = 1.0, weight: float = 10.0):
        super().__init__()
        self.margin = margin
        self.weight = weight

    def forward(self, z: torch.Tensor, program_ids: torch.Tensor
                ) -> dict[str, torch.Tensor]:
        """Compute inter-centroid repulsion.

        Args:
            z: [N, D] embeddings of all samples
            program_ids: [N] integer program identity for each sample

        Returns:
            Dict with 'repulsion_loss'
        """
        unique_ids = program_ids.unique()
        if len(unique_ids) < 2:
            return {"repulsion_loss": torch.tensor(0.0, device=z.device)}

        # Compute centroids per program
        centroids = []
        for pid in unique_ids:
            mask = program_ids == pid
            centroids.append(z[mask].mean(dim=0))
        centroids = torch.stack(centroids)  # [P, D]

        # Pairwise distances between centroids
        P = centroids.size(0)
        dists = torch.cdist(centroids, centroids, p=2)  # [P, P]

        # Hinge-based repulsion: penalize pairs closer than margin
        # Only upper triangle (avoid double-counting)
        mask = torch.triu(torch.ones(P, P, device=z.device), diagonal=1).bool()
        pair_dists = dists[mask]
        repulsion = F.relu(self.margin - pair_dists).mean()

        return {"repulsion_loss": self.weight * repulsion}


class CrossCovarianceDisentanglement(nn.Module):
    """Cross-covariance loss for factorization.

    Forces z_sem and z_opt to be statistically independent by
    penalizing their cross-covariance matrix.

    This ensures:
    - z_sem captures ONLY semantic info (invariant to optimization)
    - z_opt captures ONLY optimization info (invariant to program)
    """

    def __init__(self, weight: float = 5.0):
        super().__init__()
        self.weight = weight

    def forward(self, z_sem: torch.Tensor, z_opt: torch.Tensor
                ) -> dict[str, torch.Tensor]:
        """Penalize cross-covariance between z_sem and z_opt.

        Args:
            z_sem: [B, D_sem] semantic embeddings
            z_opt: [B, D_opt] optimization embeddings

        Returns:
            Dict with 'cross_cov_loss'
        """
        N = z_sem.size(0)
        z_sem_c = z_sem - z_sem.mean(dim=0)
        z_opt_c = z_opt - z_opt.mean(dim=0)

        # Cross-covariance: [D_sem, D_opt]
        cross_cov = (z_sem_c.T @ z_opt_c) / max(N - 1, 1)
        loss = cross_cov.pow(2).mean()

        return {"cross_cov_loss": self.weight * loss}


def _group_invariance(z: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
    """Mean squared distance of each embedding to its group centroid.

    Minimizing this pulls embeddings that share ``group_ids`` together. With
    ``group_ids = program_id`` it makes ``z`` invariant to everything that
    varies *within* a program (e.g., the optimization level). With
    ``group_ids = opt_level`` it makes ``z`` invariant to program identity.

    This is the principled, group-structured replacement for pairwise VICReg
    invariance when more than two views per anchor are available.
    """
    unique = group_ids.unique()
    if len(unique) == z.size(0):  # every sample its own group: nothing to pull
        return z.new_tensor(0.0)
    total = z.new_tensor(0.0)
    count = 0
    for g in unique:
        mask = group_ids == g
        if mask.sum() < 2:
            continue
        members = z[mask]
        centroid = members.mean(dim=0, keepdim=True)
        total = total + (members - centroid).pow(2).sum(dim=1).mean()
        count += 1
    return total / max(count, 1)


class FactorizedJEPALoss(nn.Module):
    """Group-structured factorized JEPA objective (batch form).

    Operates on a *flat* batch of ``N`` embeddings, each annotated with a
    program id and an optimization-level id, rather than on pre-paired views.
    This makes the two invariance directions explicit and correct:

    - ``z_sem`` is pulled together within each **program** group  -> invariant
      to optimization level.
    - ``z_opt`` is pulled together within each **opt-level** group -> invariant
      to program identity.

    On top of the two invariance terms it applies, for each factor:

    - VICReg variance (hinge on per-dim std) + covariance (decorrelation) to
      prevent collapse;
    - inter-centroid **repulsion** so distinct programs (resp. distinct opt
      levels) occupy separated regions, not just tight clusters;
    - cross-covariance **disentanglement** between ``z_sem``, ``z_opt`` and
      ``z_mem``.

    Total objective::

        L = inv * (I_sem + I_opt)
          + var * (V_sem + V_opt + V_mem)
          + cov * (C_sem + C_opt + C_mem)
          + R_sem + R_opt
          + D(z_sem, z_opt) + D(z_sem, z_mem) + D(z_opt, z_mem)
    """

    def __init__(
        self,
        inv_weight: float = 25.0,
        var_weight: float = 25.0,
        cov_weight: float = 1.0,
        repulsion_margin: float = 1.0,
        repulsion_weight: float = 10.0,
        cross_cov_weight: float = 5.0,
        use_repulsion: bool = True,
        use_factorization: bool = True,
        use_disentanglement: bool = True,
    ):
        super().__init__()
        self.inv_weight = inv_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.use_repulsion = use_repulsion
        self.use_factorization = use_factorization
        self.use_disentanglement = use_disentanglement
        self._vic = VICRegLoss(inv_weight, var_weight, cov_weight)
        self.repulsion = InterCentroidRepulsion(repulsion_margin, repulsion_weight)
        self.cross_cov = CrossCovarianceDisentanglement(cross_cov_weight)

    def forward(
        self,
        z_sem: torch.Tensor,
        z_opt: torch.Tensor,
        z_mem: torch.Tensor,
        program_ids: torch.Tensor,
        opt_level_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        losses: dict[str, torch.Tensor] = {}

        # --- Invariance (group-structured) ---
        inv_sem = _group_invariance(z_sem, program_ids)
        if self.use_factorization:
            inv_opt = _group_invariance(z_opt, opt_level_ids)
        else:
            # No factorization: opt subspace shares the program-invariance target.
            inv_opt = _group_invariance(z_opt, program_ids)
        losses["inv_sem"] = inv_sem
        losses["inv_opt"] = inv_opt

        # --- Variance + covariance (anti-collapse) per factor ---
        var = (self._vic._variance_loss(z_sem) + self._vic._variance_loss(z_opt)
               + self._vic._variance_loss(z_mem))
        cov = (self._vic._covariance_loss(z_sem) + self._vic._covariance_loss(z_opt)
               + self._vic._covariance_loss(z_mem))
        losses["var"] = var
        losses["cov"] = cov

        total = (self.inv_weight * (inv_sem + inv_opt)
                 + self.var_weight * var
                 + self.cov_weight * cov)

        # --- Repulsion (separation) ---
        if self.use_repulsion:
            rep_sem = self.repulsion(z_sem, program_ids)["repulsion_loss"]
            rep_opt = (self.repulsion(z_opt, opt_level_ids)["repulsion_loss"]
                       if self.use_factorization else z_sem.new_tensor(0.0))
            losses["rep_sem"] = rep_sem
            losses["rep_opt"] = rep_opt
            total = total + rep_sem + rep_opt

        # --- Disentanglement (cross-covariance) ---
        if self.use_disentanglement and self.use_factorization:
            d_so = self.cross_cov(z_sem, z_opt)["cross_cov_loss"]
            d_sm = self.cross_cov(z_sem, z_mem)["cross_cov_loss"]
            d_om = self.cross_cov(z_opt, z_mem)["cross_cov_loss"]
            losses["dis_sem_opt"] = d_so
            losses["dis_sem_mem"] = d_sm
            losses["dis_opt_mem"] = d_om
            total = total + d_so + d_sm + d_om

        losses["loss"] = total
        return losses


class JEPALoss(nn.Module):
    """Complete JEPA training objective.

    Combines:
    1. VICReg on z_sem: attraction within same-program views
    2. VICReg on z_opt: attraction within same-optimization views
    3. Inter-centroid repulsion on z_sem (cluster separation)
    4. Cross-covariance disentanglement (z_sem ⊥ z_opt ⊥ z_mem)
    5. Optional predictor loss (predict target from context)

    Training setup:
    - Views = same program compiled at different -O levels
    - z_sem should be INVARIANT to optimization level
    - z_opt should be INVARIANT to program identity
    """

    def __init__(
        self,
        vicreg_inv: float = 25.0,
        vicreg_var: float = 25.0,
        vicreg_cov: float = 1.0,
        repulsion_margin: float = 1.0,
        repulsion_weight: float = 10.0,
        cross_cov_weight: float = 5.0,
    ):
        super().__init__()
        self.vicreg_sem = VICRegLoss(vicreg_inv, vicreg_var, vicreg_cov)
        self.vicreg_opt = VICRegLoss(vicreg_inv, vicreg_var, vicreg_cov)
        self.repulsion = InterCentroidRepulsion(repulsion_margin, repulsion_weight)
        self.cross_cov = CrossCovarianceDisentanglement(cross_cov_weight)

    def forward(
        self,
        z_sem_1: torch.Tensor,
        z_sem_2: torch.Tensor,
        z_opt_1: torch.Tensor,
        z_opt_2: torch.Tensor,
        z_mem_1: torch.Tensor,
        z_mem_2: torch.Tensor,
        program_ids: torch.Tensor,
        opt_level_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Compute full JEPA loss.

        Args:
            z_sem_1, z_sem_2: Semantic embeddings from two views
            z_opt_1, z_opt_2: Optimization embeddings from two views
            z_mem_1, z_mem_2: Memory embeddings from two views
            program_ids: [B] which program each sample belongs to
            opt_level_ids: [B] which -O level each sample was compiled at

        Returns:
            Dict with total 'loss' and all component losses
        """
        losses = {}

        # 1. VICReg on z_sem: same program → same z_sem (attract)
        sem_vicreg = self.vicreg_sem(z_sem_1, z_sem_2)
        losses["sem_inv"] = sem_vicreg["inv_loss"]
        losses["sem_var"] = sem_vicreg["var_loss"]
        losses["sem_cov"] = sem_vicreg["cov_loss"]

        # 2. VICReg on z_opt: same -O level → same z_opt (attract)
        opt_vicreg = self.vicreg_opt(z_opt_1, z_opt_2)
        losses["opt_inv"] = opt_vicreg["inv_loss"]
        losses["opt_var"] = opt_vicreg["var_loss"]
        losses["opt_cov"] = opt_vicreg["cov_loss"]

        # 3. Inter-centroid repulsion on z_sem
        all_z_sem = torch.cat([z_sem_1, z_sem_2], dim=0)
        all_prog_ids = torch.cat([program_ids, program_ids], dim=0)
        repulsion = self.repulsion(all_z_sem, all_prog_ids)
        losses["repulsion"] = repulsion["repulsion_loss"]

        # 4. Cross-covariance disentanglement
        all_z_opt = torch.cat([z_opt_1, z_opt_2], dim=0)
        all_z_mem = torch.cat([z_mem_1, z_mem_2], dim=0)
        cc_sem_opt = self.cross_cov(all_z_sem, all_z_opt)
        cc_sem_mem = self.cross_cov(all_z_sem, all_z_mem)
        cc_opt_mem = self.cross_cov(all_z_opt, all_z_mem)
        losses["cross_cov_sem_opt"] = cc_sem_opt["cross_cov_loss"]
        losses["cross_cov_sem_mem"] = cc_sem_mem["cross_cov_loss"]
        losses["cross_cov_opt_mem"] = cc_opt_mem["cross_cov_loss"]

        # Total loss
        total = (
            sem_vicreg["loss"] +
            opt_vicreg["loss"] +
            repulsion["repulsion_loss"] +
            cc_sem_opt["cross_cov_loss"] +
            cc_sem_mem["cross_cov_loss"] +
            cc_opt_mem["cross_cov_loss"]
        )
        losses["loss"] = total

        return losses
