"""
Métricas de evaluación — MSCD-Net
===================================
Implementa las métricas definidas en la Tabla I del paper.

Fase pretrain (DFC2020, 10 clases):
    mIoU, Kappa

Fase finetune (SECOND, 6 clases, SCD completo):
    LSS:  mIoU, Kappa
    BCD:  cIoU, bmIoU, KC, F1
    SCD:  SeK, Fscd
"""

import numpy as np
import torch

IGNORE_INDEX = 255


# ─────────────────────────────────────────────────────────────────────────────
# LSS — Land Semantic Segmentation
# ─────────────────────────────────────────────────────────────────────────────


class SegmentationMetrics:
    """
    mIoU (Mean Intersection over Union) y Coeficiente Kappa para segmentación semántica.
    Compatible con DFC2020 (10 clases) y SECOND (6 clases).
    """

    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        # matriz de confusión
        self.cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            preds   [B, H, W] o [H, W]: predicciones (índices de clase)
            targets [B, H, W] o [H, W]: ground truth
        """
        p = preds.numpy().flatten().astype(np.int64)
        t = targets.numpy().flatten().astype(np.int64)

        # pone en verdadero todos los valores que sean diferentes a 255
        mask = t != self.ignore_index
        # deja solo los valores uqe son diferentes a 255, los demas los corta del arreglo
        # los convierte a un vector unidimensional
        p, t = p[mask], t[mask]

        self.tp += int(((p == 1) & (t == 1)).sum())
        self.fp += int(((p == 1) & (t == 0)).sum())
        self.tn += int(((p == 0) & (t == 0)).sum())
        self.fn += int(((p == 0) & (t == 1)).sum())

        # Acumular matriz de confusión
        valid_mask = (
            (p >= 0) & (p < self.num_classes) & (t >= 0) & (t < self.num_classes)
        )
        np.add.at(self.cm, (t[valid_mask], p[valid_mask]), 1)

    def compute_miou(self) -> float:
        """mIoU (Mean Intersection over Union) Calcula la media de coeficiente de el area de la interseccion y la union entre baounding boxes.
        Para saber que tanto se parece su intersección con la únion, entre más cercano a 1, mejor es la predicción.

        Returns:
            float: valor entre 0 y 1.
        """
        iou = []
        for c in range(self.num_classes):
            # positivos totales
            tp = self.cm[c, c]
            # falsos negativos
            fn = self.cm[c, :].sum() - tp
            # falsos positivos
            fp = self.cm[:, c].sum() - tp
            d = tp + fn + fp
            if d > 0:
                iou.append(tp / d)
        return float(np.mean(iou)) if iou else 0.0
    
    def compute_bmiou(self) -> float:
        iou_c = self.tp / (self.tp + self.fp + self.fn + 1e-8)
        iou_nc = self.tn / (self.tn + self.fp + self.fn + 1e-8)
        return float((iou_c + iou_nc) / 2.0)

    def compute_kappa(self) -> float:
        """Mide el grado de similitud entre las predicciones y los targets, a más alto,
        mayor acuerdo entre los dos.

        Returns:
            float: _description_
        """
        # suma todos los resultados, es decir, el numero de predicciones totales
        n = self.cm.sum()
        if n == 0:
            return 0.0
        # las que estan en la diagonal, es decir, los aciertos, los suma y los divide entre el total
        oa = np.diag(self.cm).sum() / n
        # axis 1 filas, axis two columnas
        pe = (self.cm.sum(axis=1) * self.cm.sum(axis=0)).sum() / (n**2)
        return float((oa - pe) / (1.0 - pe + 1e-8))

    def compute_all(self) -> dict:
        return {"mIoU": self.compute_miou(), "Kappa": self.compute_kappa()}


# ─────────────────────────────────────────────────────────────────────────────
# BCD — Binary Change Detection
# ─────────────────────────────────────────────────────────────────────────────


class BinaryChangeMetrics:
    """cIoU, bmIoU, KC (Kappa), F1 para cambio binario."""

    def __init__(self, ignore_index: int = IGNORE_INDEX):
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        self.tp = self.fp = self.tn = self.fn = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        p = preds.numpy().flatten().astype(np.int64)
        t = targets.numpy().flatten().astype(np.int64)

        mask = t != self.ignore_index
        p, t = p[mask], t[mask]

        self.tp += int(((p == 1) & (t == 1)).sum())
        self.fp += int(((p == 1) & (t == 0)).sum())
        self.tn += int(((p == 0) & (t == 0)).sum())
        self.fn += int(((p == 0) & (t == 1)).sum())

    def compute_ciou(self) -> float:
        d = self.tp + self.fp + self.fn
        return float(self.tp / (d + 1e-8)) if d else 0.0

    def compute_f1(self) -> float:
        pre = self.tp / (self.tp + self.fp + 1e-8)
        rec = self.tp / (self.tp + self.fn + 1e-8)
        return float(2 * pre * rec / (pre + rec + 1e-8))

    def compute_kappa(self) -> float:
        n = self.tp + self.fp + self.tn + self.fn
        oa = (self.tp + self.tn) / (n + 1e-8)
        pe = (
            (self.tp + self.fn) * (self.tp + self.fp)
            + (self.tn + self.fp) * (self.tn + self.fn)
        ) / (n**2 + 1e-8)
        return float((oa - pe) / (1.0 - pe + 1e-8))

    def compute_bmiou(self) -> float:
        iou_c = self.tp / (self.tp + self.fp + self.fn + 1e-8)
        iou_nc = self.tn / (self.tn + self.fp + self.fn + 1e-8)
        return float((iou_c + iou_nc) / 2.0)

    def compute_all(self) -> dict:
        return {
            "cIoU": self.compute_ciou(),
            "bmIoU": self.compute_bmiou(),
            "KC": self.compute_kappa(),
            "F1": self.compute_f1(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# SCD — Semantic Change Detection
# ─────────────────────────────────────────────────────────────────────────────


class SCDMetrics:
    """
    SeK (Separated Kappa) y Fscd para cambio semántico.
    Definiciones según Tabla I del paper MSCD-Net.
    """

    def __init__(self, num_classes: int = 6, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        # Matriz de confusión sobre cambios semánticos (excluye q_00)
        # Dimensión: (N*N + 1) × (N*N + 1)
        # índice 0 = no-cambio, índices 1…N*N = transiciones
        n = num_classes * num_classes + 1
        self.reset(n)

    def reset(self, n=None):
        if n is None:
            n = self.num_classes * self.num_classes + 1
        self._n = n
        self.q = np.zeros((n, n), dtype=np.int64)

    def update(
        self,
        pred_seg_t1: torch.Tensor,
        pred_seg_t2: torch.Tensor,
        pred_bc: torch.Tensor,
        true_seg_t1: torch.Tensor,
        true_seg_t2: torch.Tensor,
        true_bc: torch.Tensor,
    ):
        """
        Todos los tensores: [B, H, W] con valores int.
        pred_bc y true_bc: 0 = no-cambio, 1 = cambio.
        """
        N = self.num_classes
        ps1 = pred_seg_t1.numpy().flatten().astype(np.int64)
        ps2 = pred_seg_t2.numpy().flatten().astype(np.int64)
        pbc = pred_bc.numpy().flatten().astype(np.int64)
        ts1 = true_seg_t1.numpy().flatten().astype(np.int64)
        ts2 = true_seg_t2.numpy().flatten().astype(np.int64)
        tbc = true_bc.numpy().flatten().astype(np.int64)

        valid = (ts1 != self.ignore_index) & (ts2 != self.ignore_index)

        # Índice de cambio semántico ground truth
        true_sc = np.zeros(valid.sum(), dtype=np.int64)
        changed_gt = tbc[valid] == 1
        true_sc[changed_gt] = ts1[valid][changed_gt] * N + ts2[valid][changed_gt] + 1

        # Índice de cambio semántico predicho
        pred_sc = np.zeros(valid.sum(), dtype=np.int64)
        changed_pd = pbc[valid] == 1
        pred_sc[changed_pd] = ps1[valid][changed_pd] * N + ps2[valid][changed_pd] + 1

        # Acumular en q (excluir q_00: filas y cols donde ambos son 0)
        mask_q = ~((pred_sc == 0) & (true_sc == 0))
        np.add.at(self.q, (pred_sc[mask_q], true_sc[mask_q]), 1)

    def compute_sek(self) -> float:
        """SeK = exp(Σ IoU_c - |C|) * (ρ - η) / (1 - η)"""
        q = self.q.astype(np.float64)
        n = q.sum()
        if n == 0:
            return 0.0

        iou_list = []
        for c in range(1, self._n):
            tp = q[c, c]
            fp = q[:, c].sum() - tp
            fn = q[c, :].sum() - tp
            if tp + fp + fn > 0:
                iou_list.append(tp / (tp + fp + fn))

        if not iou_list:
            return 0.0

        rho = np.diag(q).sum() / n
        pe = (q.sum(axis=0) * q.sum(axis=1)).sum() / (n**2)
        sek = np.exp(sum(iou_list) - len(iou_list)) * (rho - pe) / (1.0 - pe + 1e-8)
        return float(sek)

    def compute_fscd(self) -> float:
        """Fscd = 2 · P_scd · R_scd / (P_scd + R_scd)"""
        q = self.q[1:, 1:].astype(np.float64)  # excluir fila/col 0 (no-cambio)
        if q.sum() == 0:
            return 0.0
        p = np.diag(q).sum() / (q.sum(axis=1).sum() + 1e-8)
        r = np.diag(q).sum() / (q.sum(axis=0).sum() + 1e-8)
        return float(2 * p * r / (p + r + 1e-8))

    def compute_all(self) -> dict:
        return {"SeK": self.compute_sek(), "Fscd": self.compute_fscd()}


# ─────────────────────────────────────────────────────────────────────────────
# Utilidad: imprimir resumen de métricas
# ─────────────────────────────────────────────────────────────────────────────


def print_metrics_summary(
    seg_m: SegmentationMetrics,
    cd_m: BinaryChangeMetrics,
    scd_m: SCDMetrics = None,
    prefix: str = "  ",
):
    seg = seg_m.compute_all()
    cd = cd_m.compute_all()
    print(f"{prefix}LSS  → mIoU: {seg['mIoU']:.4f}  Kappa: {seg['Kappa']:.4f}")
    print(
        f"{prefix}BCD  → cIoU: {cd['cIoU']:.4f}  bmIoU: {cd['bmIoU']:.4f}  "
        f"KC: {cd['KC']:.4f}  F1: {cd['F1']:.4f}"
    )
    if scd_m is not None:
        scd = scd_m.compute_all()
        print(f"{prefix}SCD  → SeK:  {scd['SeK']:.4f}  Fscd: {scd['Fscd']:.4f}")
