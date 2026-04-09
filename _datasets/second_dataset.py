"""
SECOND Dataset — Fine-tuning (Semantic Change Detection completo)
=================================================================
Yang et al., "Asymmetric Siamese Networks for Semantic Change Detection
in Aerial Images", IEEE TGRS 2022.
https://captain-whu.github.io/SCD/

Modalidad: imágenes aéreas ópticas RGB (unimodal, bi-temporal).

Clases semánticas (6 clases, índice 0 = sin etiqueta / ignorar):
    0: No label   ← ignorado durante entrenamiento
    1: Ground       → re-indexado a 0
    2: Trees        → re-indexado a 1
    3: Low veg.     → re-indexado a 2
    4: Water        → re-indexado a 3
    5: Buildings    → re-indexado a 4
    6: Playgrounds  → re-indexado a 5

NUM_CLASSES = 6

Estructura de directorios esperada:
    root/
      train/
        im1/    *.png   (imagen aérea T1, RGB)
        im2/    *.png   (imagen aérea T2, RGB)
        label1/ *.png   (etiqueta semántica T1, valores 0–6)
        label2/ *.png   (etiqueta semántica T2, valores 0–6)
      val/
        im1/ im2/ label1/ label2/
      test/
        im1/ im2/ label1/ label2/

Los mapas de cambio (binario y semántico) se derivan automáticamente
a partir de label1 y label2, igual que en el paper SECOND original.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

# ── Definición de clases ─────────────────────────────────────────────────────

SECOND_LABELS = {
    0: "No label",  # ignorado
    1: "Ground",
    2: "Trees",
    3: "Low vegetation",
    4: "Water",
    5: "Buildings",
    6: "Playgrounds",
}

NUM_CLASSES_SECOND = 6  # clases válidas (1–6), re-indexadas a 0–5
IGNORE_INDEX = 255

# Normalización ImageNet (compatible con encoder pre-entrenado)
RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ── Dataset ──────────────────────────────────────────────────────────────────


class SECONDDataset(Dataset):
    """
    Dataset SECOND para el fine-tuning completo de SCD.

    Contiene pares bi-temporales con etiquetas semánticas en T1 y T2.
    Los mapas de cambio binario y semántico se generan automáticamente.

    Args:
        root       (str):  Ruta raíz del dataset SECOND.
        split      (str):  'train' | 'val' | 'test'.
        patch_size (int):  Tamaño del parche. SECOND ya viene en 512×512,
                           usar patch_size=512 para no hacer crop.
        augment    (bool): Activar data augmentation (solo en 'train').
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        patch_size: int = 512,
        augment: bool = True,
    ):
        self.root = root
        self.split = split
        self.patch_size = patch_size
        self.augment = augment and (split == "train")

        self.im1_dir = os.path.join(root, split, "im1")
        self.im2_dir = os.path.join(root, split, "im2")
        self.lbl1_dir = os.path.join(root, split, "label1")
        self.lbl2_dir = os.path.join(root, split, "label2")

        self._check_dirs()

        self.file_list = sorted(
            [
                f
                for f in os.listdir(self.im1_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
        )

        if len(self.file_list) == 0:
            raise RuntimeError(f"No se encontraron imágenes en {self.im1_dir}.")

        print(
            f"[SECOND] split='{split}' | {len(self.file_list)} pares | "
            f"patch_size={patch_size} | augment={self.augment}"
        )

    # ── Helpers privados ─────────────────────────────────────────────────────

    def _check_dirs(self):
        for d in [self.im1_dir, self.im2_dir, self.lbl1_dir, self.lbl2_dir]:
            if not os.path.isdir(d):
                raise FileNotFoundError(
                    f"Directorio no encontrado: {d}\n"
                    "Verifica la estructura: root/split/im1|im2|label1|label2/"
                )

    def _load_image(self, path: str) -> torch.Tensor:
        """
        Lee imagen RGB (PNG/JPG) y la normaliza con stats ImageNet.
        Retorna tensor float32 [3, H, W].
        """
        img = np.array(Image.open(path).convert("RGB"), dtype=np.float32)
        img = img / 255.0  # [0, 1]
        img = img.transpose(2, 0, 1)  # [3, H, W]
        img = (img - RGB_MEAN[:, None, None]) / RGB_STD[:, None, None]
        return torch.from_numpy(img)  # [3, H, W]

    def _load_label(self, path: str) -> torch.Tensor:
        """
        Lee etiqueta semántica SECOND.
        Retorna tensor int64 [H, W] con valores 0–5 y 255 (ignorar).

        Mapeo:
            0       → 255  (sin etiqueta, ignorar)
            1 … 6   → 0 … 5  (re-indexado)
        """
        label = np.array(Image.open(path), dtype=np.int64)  # [H, W]

        out = np.full_like(label, IGNORE_INDEX)
        valid = (label >= 1) & (label <= NUM_CLASSES_SECOND)
        out[valid] = label[valid] - 1  # 1…6 → 0…5

        return torch.from_numpy(out)  # [H, W]

    def _derive_change_maps(self, label1: torch.Tensor, label2: torch.Tensor):
        """
        Deriva los mapas de cambio a partir de las etiquetas semánticas.

        Returns:
            binary_change   [H, W]:  1 = cambió, 0 = no cambió, 255 = ignorar
            semantic_change [H, W]:  codificación de la transición (ver abajo)

        Codificación del cambio semántico:
            0                          → sin cambio (no-change)
            label1 * N + label2  (+ 1) → transición específica entre clases
            255                        → píxel inválido (ignorar)

        Esto sigue la convención del paper SECOND original para calcular
        las métricas SeK y Fscd.
        """
        N = NUM_CLASSES_SECOND

        valid = (label1 != IGNORE_INDEX) & (label2 != IGNORE_INDEX)

        binary_change = torch.full_like(label1, IGNORE_INDEX)
        semantic_change = torch.full_like(label1, IGNORE_INDEX)

        # Píxeles válidos sin cambio
        no_change = valid & (label1 == label2)
        binary_change[no_change] = 0
        semantic_change[no_change] = 0

        # Píxeles válidos con cambio
        changed = valid & (label1 != label2)
        binary_change[changed] = 1
        # Codifica la transición: clase_origen * N + clase_destino + 1
        # +1 para reservar 0 al "no cambio"
        semantic_change[changed] = label1[changed] * N + label2[changed] + 1

        return binary_change, semantic_change

    def _random_crop(self, *tensors):
        """Crop aleatorio consistente para todos los tensores."""
        h = tensors[0].shape[-2]
        w = tensors[0].shape[-1]
        p = self.patch_size

        if h <= p and w <= p:
            return tensors  # ya está al tamaño correcto

        top = np.random.randint(0, max(1, h - p))
        left = np.random.randint(0, max(1, w - p))

        return tuple(
            (
                t[top : top + p, left : left + p]
                if t.dim() == 2
                else t[:, top : top + p, left : left + p]
            )
            for t in tensors
        )

    def _apply_augmentation(self, *tensors):
        """Augmentation geométrica consistente."""
        if np.random.random() > 0.5:
            tensors = tuple(torch.flip(t, dims=[-1]) for t in tensors)
        if np.random.random() > 0.5:
            tensors = tuple(torch.flip(t, dims=[-2]) for t in tensors)
        k = np.random.randint(0, 4)
        if k > 0:
            tensors = tuple(torch.rot90(t, k=k, dims=[-2, -1]) for t in tensors)
        return tensors

    # ── Interfaz Dataset ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> dict:
        fname = self.file_list[idx]

        im1 = self._load_image(os.path.join(self.im1_dir, fname))
        im2 = self._load_image(os.path.join(self.im2_dir, fname))
        label1 = self._load_label(os.path.join(self.lbl1_dir, fname))
        label2 = self._load_label(os.path.join(self.lbl2_dir, fname))

        # Derivar mapas de cambio
        binary_change, semantic_change = self._derive_change_maps(label1, label2)

        # Crop y augmentation (solo en training)
        if self.augment:
            im1, im2, label1, label2, binary_change, semantic_change = (
                self._random_crop(
                    im1, im2, label1, label2, binary_change, semantic_change
                )
            )
            im1, im2, label1, label2, binary_change, semantic_change = (
                self._apply_augmentation(
                    im1, im2, label1, label2, binary_change, semantic_change
                )
            )

        return {
            # Inputs
            "im1": im1.float(),  # [3, H, W]  imagen T1
            "im2": im2.float(),  # [3, H, W]  imagen T2
            # Ground truth LSS
            "label1": label1.long(),  # [H, W]  semántica T1
            "label2": label2.long(),  # [H, W]  semántica T2
            # Ground truth BCD
            "binary_change": binary_change.long(),  # [H, W]  cambio binario
            # Ground truth SCD
            "semantic_change": semantic_change.long(),  # [H, W]  cambio semántico
            "fname": fname,
        }
