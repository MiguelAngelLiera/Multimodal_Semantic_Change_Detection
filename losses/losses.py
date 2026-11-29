"""
Loss function for MSCD-Net

Ref.: Wang et al., IEEE TGRS 2025, Section III-E.

    L_T = L_SS + L_BC + L_SC + gamma*L_SCD
"""

import torch
import torch.nn.functional as F
from torch import nn

IGNORE_INDEX = 255


# Pretrain loss - Only LSS module (for DFC 2020)


class PretrainLoss(nn.Module):
    """
    L_SS: CE for Semantic segmentation.
    Used for training on DFC 2020.
    """

    def __init__(
        self, num_classes: int = 10, ignore_index: int = IGNORE_INDEX, weight=None
    ):
        super().__init__()
        print(f" Pesos por clase: {weight}")
        if weight is not None:
            weight = weight.float()
        self.ce = nn.CrossEntropyLoss(ignore_index=ignore_index, weight=weight)
        self.num_classes = num_classes

    def forward(self, outputs: dict, batch: dict) -> tuple[torch.Tensor, dict]:
        """
        Args:
            outputs: {'seg': [B, 10, H, W]}
            batch:   {'label': [B, H, W]}   Values between 0-7, 255=ignore
        Returns:
            loss  (scalar Tensor)
            info  (dict with values for logging)
        """
        loss = self.ce(outputs["seg"], batch["label"])
        return loss, {"L_SS": loss.item()}


# Finerune loss: L_SS + L_BC + L_SC + gamma*L_SCD  (SECOND)


def _safe_ce(logits, target, weight=None, ignore_index=IGNORE_INDEX):
    """
    CE that returns 0 with gradient if there's no valid pixels in batch.
    """
    if not (target != ignore_index).any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits, target, weight=weight, ignore_index=ignore_index)


class FinetuneLoss(nn.Module):
    """
    Complete loss of MSCD-net for SCD in SECOND DS.

    Label convention (SECOND format):
        label_t [B,H,W]: 0 = without change, 1..Nc = semantic class (only in change zones), 255 = ignore.
        change  [B,H,W]: 1 = change, 0 = without change, 255 = ignore.

    Terms:
        L_SS : CE of M_S^1 and M_S^2 against the semantic class, evaluated only
               on changed pixels (SECOND does not label land cover in
               unchanged areas). L_SS = L_SS^1 + L_SS^2 (Eq. 6 of the report).
        L_BC : BCE between M_BC and the binary change map.
        L_SC : semantic consistency using the cosine similarity between the
               T1 and T2 probabilities:
                   no change -> 1 - cos     (predictions should match)
                   change    -> max(0, cos) (predictions should differ)
        L_SCD: CE over the semantic change area maps M_SCA^t (7 classes:
               "no change" + Nc). Joint log-probabilities are built as:
                   log p(0)   = log(1 - sigmoid(bc))
                   log p(k+1) = log sigmoid(bc) + log softmax(seg_t)_k
               so this term directly optimizes what SeK and Fscd measure.
               NOTE: the exact form of L_SCD in the paper is not legible in
               the PDF, this is a differentiable implementation consistent
               with its definition l(M_SC, M_SC_hat). gamma = 1, as in the paper.

    Args:
        num_classes (int): Nc (6 in SECOND).
        w_ss, w_bc, w_sc, gamma_scd (float): weights.
        seg_class_weight (Tensor|None): weights for class for L_SS.
        bc_pos_weight (float|None): pos_weight for BCE (change unbalance).
    """

    def __init__(
        self,
        num_classes: int = 6,
        w_ss: float = 1.0,
        w_bc: float = 1.0,
        w_sc: float = 1.0,
        gamma_scd: float = 1.0,
        seg_class_weight: torch.Tensor | None = None,
        bc_pos_weight: float | None = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.w_ss, self.w_bc, self.w_sc, self.gamma = w_ss, w_bc, w_sc, gamma_scd
        if seg_class_weight is not None:
            seg_class_weight = torch.as_tensor(seg_class_weight, dtype=torch.float)
        self.register_buffer("seg_w", seg_class_weight, persistent=False)
        self.bc_pos_weight = bc_pos_weight

    @staticmethod
    def _semantic_target(label: torch.Tensor) -> torch.Tensor:
        sem = label - 1
        sem[(label == 0) | (label == IGNORE_INDEX)] = IGNORE_INDEX
        return sem

    def forward(self, outputs: dict, batch: dict) -> tuple[torch.Tensor, dict]:
        seg1, seg2, bc = outputs["seg1"], outputs["seg2"], outputs["bc"][:, 0]
        l1, l2, change = batch["label1"], batch["label2"], batch["change"]

        valid = change != IGNORE_INDEX
        chg = (change == 1).float()

        # L_SS
        l_ss = _safe_ce(seg1, self._semantic_target(l1), self.seg_w) + _safe_ce(
            seg2, self._semantic_target(l2), self.seg_w
        )

        # L_BC
        pos_w = (
            torch.tensor(self.bc_pos_weight, device=bc.device)
            if self.bc_pos_weight
            else None
        )
        l_bc_map = F.binary_cross_entropy_with_logits(
            bc, chg, pos_weight=pos_w, reduction="none"
        )
        l_bc = l_bc_map[valid].mean() if valid.any() else bc.sum() * 0.0

        # L_SC
        p1, p2 = F.softmax(seg1, dim=1), F.softmax(seg2, dim=1)
        cos = F.cosine_similarity(p1, p2, dim=1, eps=1e-6)
        l_sc_map = torch.where(chg > 0, torch.clamp(cos, min=0.0), 1.0 - cos)
        l_sc = l_sc_map[valid].mean() if valid.any() else cos.sum() * 0.0

        # L_SCD
        log_p0 = F.logsigmoid(-bc).unsqueeze(1)  # [B,1,H,W]
        log_pc = F.logsigmoid(bc).unsqueeze(1)
        l_scd = 0.0
        for seg, lab in ((seg1, l1), (seg2, l2)):
            joint = torch.cat([log_p0, log_pc + F.log_softmax(seg, dim=1)], dim=1)
            if (lab != IGNORE_INDEX).any():
                l_scd = l_scd + F.nll_loss(joint, lab, ignore_index=IGNORE_INDEX)
        l_scd = l_scd / 2.0

        total = (
            self.w_ss * l_ss + self.w_bc * l_bc + self.w_sc * l_sc + self.gamma * l_scd
        )

        def _f(x):
            return float(x.detach()) if torch.is_tensor(x) else float(x)

        info = {
            "L_SS": _f(l_ss),
            "L_BC": _f(l_bc),
            "L_SC": _f(l_sc),
            "L_SCD": _f(l_scd),
        }
        return total, info
