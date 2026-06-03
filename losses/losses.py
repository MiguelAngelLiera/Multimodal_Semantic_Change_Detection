"""
Loss function for MSCD-Net

Ref.: Wang et al., IEEE TGRS 2025, Section III-E.
"""

from typing import Tuple

import torch
import torch.nn as nn

IGNORE_INDEX = 255


# ─────────────────────────────────────────────────────────────────────────────
# PRETRAIN LOSS — solo L_SS  (DFC2020)
# ─────────────────────────────────────────────────────────────────────────────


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

    def forward(self, outputs: dict, batch: dict) -> Tuple[torch.Tensor, dict]:
        """
        Args:
            outputs: {'seg': [B, 10, H, W]}
            batch:   {'label': [B, H, W]}   Values between 0-7, 255=ignorar
        Returns:
            loss  (scalar Tensor)
            info  (dict con valores para logging)
        """
        loss = self.ce(outputs["seg"], batch["label"])
        return loss, {"L_SS": loss.item()}
