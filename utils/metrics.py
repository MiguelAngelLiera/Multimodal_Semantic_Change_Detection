"""
Evaluation Metrics - MSCD-Net:

Implements metrics defined in the papper.
"""

import numpy as np
import torch

IGNORE_INDEX = 255


# LSS — Land Semantic Segmentation
class SegmentationMetrics:
    """
    Core metrics to calculate in Segmentation step:

    mIoU (Mean Intersection over Union)
    Kappa Coefficient for semantic segmentation..
    """

    def __init__(self, num_classes: int, ignore_index: int = IGNORE_INDEX):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.reset()

    def reset(self):
        # matriz de confusión
        self.cm = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)
        self.tp = self.fp = self.tn = self.fn = 0

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        """
        Args:
            preds   [B, H, W] o [H, W]: predictions (class' indexes)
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
        """mIoU (Mean Intersection over Union):
        Calculates the average of the coefficient of the area over the intersection and the union between bounding boxes.
        To know how the intersection relates the intersection. As closer to 1, better the prediction.

        Returns:
            float: [0,1].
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
