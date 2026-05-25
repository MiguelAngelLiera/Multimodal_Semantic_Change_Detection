"""
Funciones de pérdida para MSCD-Net
====================================
Fase pretrain  (DFC2020, 10 clases): PretrainLoss  = L_SS
Fase finetune  (SECOND,   6 clases): FinetuneLoss  = L_SS + L_BC + L_SC + L_SCD

Referencia de ecuaciones: Wang et al., IEEE TGRS 2025, Sección III-E.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = 255


# ─────────────────────────────────────────────────────────────────────────────
# PRETRAIN LOSS — solo L_SS  (DFC2020)
# ─────────────────────────────────────────────────────────────────────────────


class PretrainLoss(nn.Module):
    """
    L_SS: Cross-Entropy para segmentación semántica.
    Usado durante el preentrenamiento con DFC2020 (10 clases válidas).
    La clase 0 del DFC2020 (No Data) ya fue mapeada a 255 en el dataset.
    """

    def __init__(self, num_classes: int = 10, ignore_index: int = IGNORE_INDEX, weight = None):
        super().__init__()
        print(f" Pesos por clase: {weight}")
        if weight is not None:
            weight = weight.float()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=weight)
        self.num_classes = num_classes

    def forward(self, outputs: dict, batch: dict):
        """
        Args:
            outputs: {'seg': [B, 10, H, W]}
            batch:   {'label': [B, H, W]}   valores 0–9, 255=ignorar
        Returns:
            loss  (scalar Tensor)
            info  (dict con valores para logging)
        """
        loss = self.ce(outputs["seg"], batch["label"])
        return loss, {"L_SS": loss.item()}


# ─────────────────────────────────────────────────────────────────────────────
# COMPONENTES DE LA FINETUNE LOSS
# ─────────────────────────────────────────────────────────────────────────────


class SemanticConsistencyLoss(nn.Module):
    """
    L_SC: Pérdida de consistencia semántica (Ec. 4 del paper).

    Intuición:
        - En regiones SIN cambio:  las predicciones T1 y T2 deben ser similares
          → penalizar (1 − cosine_similarity)
        - En regiones CON cambio:  las predicciones T1 y T2 deben ser distintas
          → penalizar max(0, cosine_similarity)
    """

    def forward(
        self, seg_t1: torch.Tensor, seg_t2: torch.Tensor, binary_change: torch.Tensor
    ) -> torch.Tensor:

        p1 = F.softmax(seg_t1, dim=1)
        p2 = F.softmax(seg_t2, dim=1)

        cos_sim = F.cosine_similarity(p1, p2, dim=1)  # [B, H, W]

        valid = binary_change != IGNORE_INDEX
        unchanged = valid & (binary_change == 0)
        changed = valid & (binary_change == 1)

        loss = seg_t1.new_tensor(0.0)

        if unchanged.any():
            loss = loss + (1.0 - cos_sim[unchanged]).mean()

        if changed.any():
            loss = loss + torch.clamp(cos_sim[changed], min=0.0).mean()

        return loss


class SCDHuberLoss(nn.Module):
    """
    L_SCD: Huber loss sobre el mapa de cambio semántico (Ec. 5–6 del paper).
    gamma es el coeficiente de balance (por defecto 1.0, rango recomendado [0.25, 8]).
    """

    def __init__(self, gamma: float = 1.0):
        super().__init__()
        self.huber = nn.HuberLoss(delta=gamma, reduction="mean")

    def forward(
        self, bc_prob: torch.Tensor, semantic_change: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            bc_prob          [B, H, W]: probabilidad de cambio (sigmoid o softmax slice)
            semantic_change  [B, H, W]: etiqueta de cambio semántico (0=no-cambio, >0=cambio)
        """
        valid = semantic_change != IGNORE_INDEX
        if not valid.any():
            return bc_prob.new_tensor(0.0)

        # Target binario normalizado: 0 si no-cambio, 1 si cualquier cambio semántico
        target = (semantic_change[valid] > 0).float()
        pred = bc_prob[valid]

        return self.huber(pred, target)


# ─────────────────────────────────────────────────────────────────────────────
# FINETUNE LOSS — L_SS + L_BC + L_SC + L_SCD  (SECOND)
# ─────────────────────────────────────────────────────────────────────────────


class FinetuneLoss(nn.Module):
    """
    Loss total para fine-tuning en SECOND (6 clases, SCD completo).

    L_Total = w_ss * L_SS + w_bc * L_BC + w_sc * L_SC + w_scd * L_SCD

    Pesos por defecto del paper: todos = 1.0,
    con L_SC y L_SCD con peso reducido (0.5) por ser auxiliares.
    """

    def __init__(
        self,
        num_classes: int = 6,
        ignore_index: int = IGNORE_INDEX,
        gamma: float = 1.0,
        w_ss: float = 1.0,
        w_bc: float = 1.0,
        w_sc: float = 0.5,
        w_scd: float = 0.5,
    ):
        super().__init__()

        self.w_ss = w_ss
        self.w_bc = w_bc
        self.w_sc = w_sc
        self.w_scd = w_scd

        # L_SS: segmentación semántica en T1 y T2
        self.ce_ss = nn.CrossEntropyLoss(ignore_index=ignore_index)

        # L_BC: cambio binario — peso mayor a la clase 'cambio' (desequilibrio de clases)
        self.ce_bc = nn.CrossEntropyLoss(
            weight=torch.tensor([0.5, 2.0]),  # [no-cambio, cambio]
            ignore_index=ignore_index,
        )

        # L_SC: consistencia semántica
        self.sc_loss = SemanticConsistencyLoss()

        # L_SCD: cambio semántico (Huber)
        self.scd_loss = SCDHuberLoss(gamma=gamma)

    def forward(self, outputs: dict, batch: dict):
        """
        Args:
            outputs: {
                'seg_t1':        [B, 6, H, W],
                'seg_t2':        [B, 6, H, W],
                'binary_change': [B, 2, H, W],
            }
            batch: {
                'label1':          [B, H, W],
                'label2':          [B, H, W],
                'binary_change':   [B, H, W],
                'semantic_change': [B, H, W],
            }
        Returns:
            loss (scalar Tensor), info (dict para logging)
        """
        dev = outputs["seg_t1"].device

        # ── L_SS ─────────────────────────────────────────────────────────────
        l_ss1 = self.ce_ss(outputs["seg_t1"], batch["label1"].to(dev))
        l_ss2 = self.ce_ss(outputs["seg_t2"], batch["label2"].to(dev))
        l_ss = (l_ss1 + l_ss2) * 0.5

        # ── L_BC ─────────────────────────────────────────────────────────────
        # Mover weight del CrossEntropyLoss al dispositivo correcto
        self.ce_bc.weight = self.ce_bc.weight.to(dev)
        l_bc = self.ce_bc(outputs["binary_change"], batch["binary_change"].to(dev))

        # ── L_SC ─────────────────────────────────────────────────────────────
        l_sc = self.sc_loss(
            outputs["seg_t1"],
            outputs["seg_t2"],
            batch["binary_change"].to(dev),
        )

        # ── L_SCD ────────────────────────────────────────────────────────────
        bc_prob = F.softmax(outputs["binary_change"], dim=1)[:, 1]  # prob. de cambio
        l_scd = self.scd_loss(bc_prob, batch["semantic_change"].to(dev))

        # ── L_Total ──────────────────────────────────────────────────────────
        total = (
            self.w_ss * l_ss + self.w_bc * l_bc + self.w_sc * l_sc + self.w_scd * l_scd
        )

        info = {
            "L_total": total.item(),
            "L_SS": l_ss.item(),
            "L_BC": l_bc.item(),
            "L_SC": l_sc.item(),
            "L_SCD": l_scd.item(),
        }
        return total, info
