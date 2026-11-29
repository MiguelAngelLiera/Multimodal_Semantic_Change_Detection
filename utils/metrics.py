"""
Evaluation Metrics - MSCD-Net:

Implements metrics defined in the papper.

    SegmentationMetrics : LSS (pretrain DFC2020)  -> mIoU, Kappa, OA
    SCDMetrics          : SCD (finetune SECOND)   -> OA, mIoU, SeK, Fscd
                          + auxiliary BC and LSS metrics.

Confusion matrices are accumulated with torch.bincount, so the per-batch cost
is low and the metrics can be computed every epoch for both training and
validation.
"""

import math

import numpy as np
import torch

IGNORE_INDEX = 255


def _confusion(gt: torch.Tensor, pred: torch.Tensor, n: int) -> np.ndarray:
    """Confusion matrix [n, n] with rows = ground truth, columns = prediction."""
    gt = gt.reshape(-1).long().cpu()
    pred = pred.reshape(-1).long().cpu()
    mask = (gt >= 0) & (gt < n) & (pred >= 0) & (pred < n)
    cm = torch.bincount(gt[mask] * n + pred[mask], minlength=n * n)
    return cm.reshape(n, n).numpy().astype(np.int64)


def cohen_kappa(cm: np.ndarray) -> float:
    n = cm.sum()
    if n == 0:
        return 0.0
    po = np.diag(cm).sum() / n
    pe = float((cm.sum(axis=1) * cm.sum(axis=0)).sum()) / (n**2)
    if pe >= 1.0:
        return 0.0
    return float((po - pe) / (1.0 - pe))


def mean_iou(cm: np.ndarray) -> float:
    """mIoU over the classes present (in GT or in the prediction)."""
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(axis=1) + cm.sum(axis=0) - tp
    valid = denom > 0
    return float((tp[valid] / denom[valid]).mean()) if valid.any() else 0.0


# LSS - Land Semantic Segmentation
class SegmentationMetrics:
    """
    Core metrics to calculate in Segmentation step:

    mIoU (Mean Intersection over Union)
    Kappa Coefficient for semantic segmentation.
    OA (Overall Accuracy)
    """

    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        # matriz de confusión (filas = GT, columnas = predicción)
        self.cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            preds   [B, H, W] or [H, W]: predictions (class' indexes)
            targets [B, H, W] or [H, W]: ground truth (ignore_index is discarded)
        """
        self.cm += _confusion(targets, preds, self.num_classes)

    def compute_miou(self) -> float:
        """mIoU: per-class mean of TP / (TP + FP + FN). [0, 1]"""
        return mean_iou(self.cm)

    def compute_iou_per_class(self) -> list:
        tp = np.diag(self.cm).astype(np.float64)
        denom = self.cm.sum(axis=1) + self.cm.sum(axis=0) - tp
        return [float(t / d) if d > 0 else float("nan") for t, d in zip(tp, denom)]

    def compute_kappa(self) -> float:
        """Agreement between predictions and targets, corrected for chance."""
        return cohen_kappa(self.cm)

    def compute_oa(self) -> float:
        n = self.cm.sum()
        return float(np.diag(self.cm).sum() / n) if n else 0.0

    def compute_all(self) -> dict:
        return {
            "mIoU": self.compute_miou(),
            "Kappa": self.compute_kappa(),
            "OA": self.compute_oa(),
        }


# SCD - Semantic Change Detection
class SCDMetrics:
    """
    Standard SECOND metrics (Yang et al. 2022, Bi-SRNet reference
    implementation), as used in Table VI of MSCD-Net.

    A confusion matrix H [(Nc+1) x (Nc+1)] is accumulated between the
    predicted semantic change area maps (M_SCA^1, M_SCA^2) and the labels
    (0 = no change, 1..Nc = class). Both time steps are accumulated into the
    same matrix.

        OA   = trace(H) / sum(H)
        mIoU = (IoU_nc + IoU_c) / 2, with H collapsed to change / no change
        SeK  = Kappa(H with H[0,0] = 0) * exp(IoU_c) / e
        Fscd = F1 of the semantic change detection
               P = sum(diag(H[1:,1:])) / #pixels predicted as change
               R = sum(diag(H[1:,1:])) / #pixels with change in GT

    Auxiliary:
        BC_F1, BC_IoU, BC_Precision, BC_Recall : binary change (M_BC)
        LSS_mIoU                               : segmentation (Nc classes)
                                                  on changed pixels
    """

    def __init__(self, num_classes: int = 6, threshold: float = 0.5):
        self.nc = num_classes
        self.n = num_classes + 1
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.hist = np.zeros((self.n, self.n), dtype=np.int64)
        self.bc_cm = np.zeros((2, 2), dtype=np.int64)
        self.lss_cm = np.zeros((self.nc, self.nc), dtype=np.int64)

    @torch.no_grad()
    def update(self, outputs: dict, batch: dict):
        from models.mscd_net import derive_scd_maps

        maps = derive_scd_maps(outputs, self.threshold)
        for t in (1, 2):
            gt = batch[f"label{t}"].detach().cpu()
            self.hist += _confusion(gt, maps[f"sca{t}"].cpu(), self.n)
            changed = (gt > 0) & (gt != IGNORE_INDEX)
            self.lss_cm += _confusion(
                gt[changed] - 1, maps[f"sem{t}"].cpu()[changed], self.nc
            )
        self.bc_cm += _confusion(batch["change"].detach().cpu(), maps["bc"].cpu(), 2)

    def compute_all(self) -> dict:
        H = self.hist.astype(np.float64)
        total = H.sum()
        if total == 0:
            return {k: 0.0 for k in ("OA", "mIoU", "SeK", "Fscd")}

        oa = np.diag(H).sum() / total

        # binario (filas GT, columnas pred)
        c2 = np.array([[H[0, 0], H[0, 1:].sum()], [H[1:, 0].sum(), H[1:, 1:].sum()]])
        iu = np.diag(c2) / np.maximum(c2.sum(0) + c2.sum(1) - np.diag(c2), 1e-10)
        miou = iu.mean()
        iou_fg = iu[1]

        hist_n0 = H.copy()
        hist_n0[0, 0] = 0
        kappa_n0 = cohen_kappa(hist_n0)
        sek = kappa_n0 * math.exp(iou_fg) / math.e

        sc_tp = np.diag(H[1:, 1:]).sum()
        pred_change = total - H[:, 0].sum()
        gt_change = total - H[0, :].sum()
        p = sc_tp / pred_change if pred_change > 0 else 0.0
        r = sc_tp / gt_change if gt_change > 0 else 0.0
        fscd = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        # cambio binario
        _, fp, fn, tp = self.bc_cm.ravel().astype(np.float64)
        bc_p = tp / (tp + fp) if tp + fp > 0 else 0.0
        bc_r = tp / (tp + fn) if tp + fn > 0 else 0.0
        bc_f1 = 2 * bc_p * bc_r / (bc_p + bc_r) if bc_p + bc_r > 0 else 0.0
        bc_iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0

        return {
            "OA": float(oa),
            "mIoU": float(miou),
            "SeK": float(sek),
            "Fscd": float(fscd),
            "Kappa_n0": float(kappa_n0),
            "IoU_change": float(iou_fg),
            "BC_F1": float(bc_f1),
            "BC_IoU": float(bc_iou),
            "BC_Precision": float(bc_p),
            "BC_Recall": float(bc_r),
            "LSS_mIoU": mean_iou(self.lss_cm),
        }
