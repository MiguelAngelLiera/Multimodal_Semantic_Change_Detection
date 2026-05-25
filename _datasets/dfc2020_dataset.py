"""
DFC2020 Dataset — Preentrenamiento (segmentación semántica multimodal)
======================================================================
Data Fusion Contest 2020 (IEEE GRSS).

Modalidades disponibles:
    - SAR:  Sentinel-1 (2 canales: VV, VH), resolución 10 m
    - RGB:  Sentinel-2 (bandas ópticas), resolución 10 m

Clases semánticas (11 en total, índice 0 = No Data / ignorar):
    0:  No Data       ← se ignora durante el entrenamiento
    1:  Forest
    2:  Shrubland
    3:  Savanna
    4:  Grassland
    5:  Wetlands
    6:  Croplands
    7:  Urban/Built-up
    8:  Snow/Ice
    9:  Barren
    10: Water

NUM_CLASSES = 10  (clases válidas, re-indexadas a 0–9 internamente)

Estructura de directorios esperada:
    root/
      train/
        SAR/   *.tif   (Sentinel-1, float32, 2 canales)
        RGB/   *.tif   (Sentinel-2, uint16,  >= 3 bandas)
        gt/    *.tif   (etiquetas,  uint8,   1 banda, valores 0–10)
      val/
        SAR/
        RGB/
        gt/
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

# ── Definición de clases ─────────────────────────────────────────────────────

# DFC2020_LABELS = {
#     0: "No Data",  # ignorado
#     1: "Forest",
#     2: "Shrubland",
#     3: "Savanna",
#     4: "Grassland",
#     5: "Wetlands",
#     6: "Croplands",
#     7: "Urban/Built-up",
#     8: "Snow/Ice",
#     9: "Barren",
#     10: "Water",
# }

DFC2020_LABELS = {
    0: "Forest",
    1: "Shrubland",
    #3: "Savanna",
    2: "Grassland",
    3: "Wetlands",
    4: "Croplands",
    5: "Urban/Built-up",
    #8: "Snow/Ice",
    6: "Barren",
    7: "Water"
}

class_colors = {
    #"No Data": "#FFFFFF",           # Blanco (no visible en la barra)
    "Forest": "#0E5D0E",            # Verde oscuro
    "Shrubland": "#7B3F1B",         # Café / Marrón
    #"Savanna": "#F0E68C",           # (No aparece en tu barra, puse un Khaki estándar)
    "Grassland": "#A2D149",         # Verde claro / Lima
    "Wetlands": "#4EDCCB",          # Turquesa / Cian
    "Croplands": "#FF6F52",         # Salmón / Naranja suave
    "Urban/Built-up": "#D3D3D3",    # Rojo
    #"Snow/Ice": "#F0F8FF",          # (No aparece, puse un blanco azulado)
    "Barren": "#F0E68C",            # Gris claro
    "Water": "#4169E1"              # Azul real
}

#NUM_CLASSES_DFC2020 = 10  # clases válidas (1–10), re-indexadas a 0–9
NUM_CLASSES_DFC2020 = 8  # clases válidas (1–10) eliminando savanna/ice, re-indexadas a 0–7
IGNORE_INDEX = 255  # valor que CrossEntropyLoss ignora

# Estadísticas de normalización SAR (Sentinel-1 en escala lineal, dB típicos)
SAR_MEAN_DB = np.array([-12.0, -19.0], dtype=np.float32)  # VV, VH
SAR_STD_DB = np.array([5.0, 5.0], dtype=np.float32)

# Estadísticas ImageNet para encoder óptico pre-entrenado en ImageNet
RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SCENES = ["BandarAnzali", "BlackForest", "MexicoCity", "CapeTown", "Chabarovsk", "KippaRing", "Mumbai"]


# ── Dataset ──────────────────────────────────────────────────────────────────


class DFC2020Dataset(Dataset):
    """
    Dataset DFC2020 para preentrenamiento de los encoders SAR + óptico.

    NO contiene pares bi-temporales → se usa SOLO para la rama LSS
    (Land Semantic Segmentation) del MSCD-Net.

    Args:
        root       (str):  Ruta raíz del dataset.
        split      (str):  'train' | 'val'.
        patch_size (int):  Tamaño del parche de entrada (píxeles).
        augment    (bool): Activar data augmentation (solo en 'train').
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        patch_size: int = 256,
        augment: bool = True,
        train_list: list = None,
        re_mapping_labels: list = None
    ):
        self.root = root
        self.split = split
        self.patch_size = patch_size
        self.augment = augment and (split == "train")
        self.sar_dir = []
        self.rgb_dir = []
        self.gt_dir = []
        self.train_list = train_list
        self.re_mapping_labels =re_mapping_labels

        if not train_list:
            self.sar_dir.append(os.path.join(root, split, "SAR"))
            self.rgb_dir.append(os.path.join(root, split, "RGB"))
            self.gt_dir.append(os.path.join(root, split, "gt"))
        else:
            for scene in train_list:
                self.sar_dir.append(os.path.join(root, scene, "SAR"))
                self.rgb_dir.append(os.path.join(root, scene, "RGB"))
                self.gt_dir.append(os.path.join(root, scene, "gt"))

        self._check_dirs()

        # Lista de archivos SAR como referencia (los otros deben coincidir por nombre)
        file_list = []
        for sar_dir in self.sar_dir:
            for f in os.listdir(sar_dir):
                if f.lower().endswith((".tif", ".tiff")):
                    file_list.append(f)
        self.file_list = sorted(file_list)
        print(f"file_list[0] = {file_list[0]}")

        if len(self.file_list) == 0:
            raise RuntimeError(
                f"No se encontraron archivos .tif en {self.sar_dir}. "
                "Verifica la estructura del directorio."
            )

        print(
            f"[DFC2020] split='{split}' | {len(self.file_list)} muestras | "
            f"patch_size={patch_size} | augment={self.augment}"
        )

    # ── Helpers privados ─────────────────────────────────────────────────────

    def _check_dirs(self):
        for s_list in [self.sar_dir, self.rgb_dir, self.gt_dir]:
            for d in s_list:
                if not os.path.isdir(d):
                    raise FileNotFoundError(
                        f"Directorio no encontrado: {d}\n"
                        "Verifica la estructura: root/split/SAR|RGB|gt/"
                    )

    def _load_sar(self, path: str) -> torch.Tensor:
        """
        Lee imagen SAR (Sentinel-1).
        Retorna tensor float32 [2, H, W] normalizado.

        Normalización:
            1. Clip a valores positivos (evitar log(0))
            2. Conversión a dB:  10 * log10(valor)
            3. Estandarización:  (x - mean_dB) / std_dB
        """
        import rasterio

        with rasterio.open(path) as src:
            sar = src.read().astype(np.float32)  # [C, H, W]

        # Asegurar exactamente 2 canales (VV, VH)
        if sar.shape[0] > 2:
            sar = sar[:2]
        elif sar.shape[0] == 1:
            sar = np.concatenate([sar, sar], axis=0)

        # Normalización log (dB)
        # de momento la omitimos para pruebas
        # sar = np.clip(sar, 1e-6, None)
        # sar = 10.0 * np.log10(sar)

        # Estandarización
        sar = (sar - SAR_MEAN_DB[:, None, None]) / SAR_STD_DB[:, None, None]

        return torch.from_numpy(sar)  # [2, H, W]

    def _load_rgb(self, path: str) -> torch.Tensor:
        """
        Lee imagen óptica (Sentinel-2).
        Retorna tensor float32 [3, H, W] normalizado con stats ImageNet.

        Asume reflectancia en rango [0, 10000] (escala Sentinel-2 estándar).
        """
        import rasterio

        with rasterio.open(path) as src:
            rgb = src.read()
            rgb = rgb[[3, 2, 1], :, :]
            rgb = rgb.astype(np.float32)  # [3, H, W]

        # Escalar reflectancia Sentinel-2 a [0, 1]
        # rgb = np.clip(rgb / 10000.0, 0.0, 1.0)
        rgb = np.clip(rgb / 3000.0, 0.0, 1.0)

        # Normalización ImageNet
        rgb = (rgb - RGB_MEAN[:, None, None]) / RGB_STD[:, None, None]

        return torch.from_numpy(rgb)  # [3, H, W]

    def _load_label(self, path: str) -> torch.Tensor:
        """
        Lee etiqueta semántica DFC2020.
        Retorna tensor int64 [H, W] con valores 0–9 y 255 (ignorar).

        Mapeo:
            0         → 255  (No Data, ignorar)
            1 … 10    → 0 … 9  (re-indexado)
        """
        import rasterio

        with rasterio.open(path) as src:
            label = src.read(1).astype(np.int64)  # [H, W]

        # Clase 0 (No Data) → ignorar
        out = np.full_like(label, IGNORE_INDEX)
        valid = (label >= 1) & (label <= 10)
        out[valid] = label[valid] - 1  # 1…10 → 0…9

        return torch.from_numpy(out)  # [H, W]

    def _random_crop(self, *tensors):
        """Aplica el mismo crop aleatorio a todos los tensores dados."""
        # Dimensiones espaciales del primer tensor
        ref = tensors[0]
        h = ref.shape[-2]
        w = ref.shape[-1]
        p = self.patch_size

        # Si la imagen ya es más pequeña, hacer resize al tamaño deseado
        if h < p or w < p:
            result = []
            for t in tensors:
                if t.dim() == 2:  # etiqueta [H, W]
                    t = (
                        F.interpolate(
                            t.unsqueeze(0).unsqueeze(0).float(),
                            size=(p, p),
                            mode="nearest",
                        )
                        .squeeze()
                        .long()
                    )
                else:  # imagen [C, H, W]
                    t = F.interpolate(
                        t.unsqueeze(0),
                        size=(p, p),
                        mode="bilinear",
                        align_corners=False,
                    ).squeeze(0)
                result.append(t)
            return tuple(result)

        top = np.random.randint(0, h - p + 1)
        left = np.random.randint(0, w - p + 1)

        return tuple(
            (
                t[top : top + p, left : left + p]
                if t.dim() == 2
                else t[:, top : top + p, left : left + p]
            )
            for t in tensors
        )

    def _apply_augmentation(self, *tensors):
        """
        Augmentation geométrica consistente (misma transformación a SAR, RGB y label):
            - Flip horizontal  (p=0.5)
            - Flip vertical    (p=0.5)
            - Rotación 90° k veces (k ∈ {0,1,2,3})
        """
        if np.random.random() > 0.5:
            tensors = tuple(torch.flip(t, dims=[-1]) for t in tensors)
        if np.random.random() > 0.5:
            tensors = tuple(torch.flip(t, dims=[-2]) for t in tensors)
        k = np.random.randint(0, 4)
        if k > 0:
            tensors = tuple(torch.rot90(t, k=k, dims=[-2, -1]) for t in tensors)
        return tensors
    
    def aux_load(self, filename, split= None):
        if not split:
            scene = filename.split("_")[2]
        else:
            scene = split

        sar =self._load_sar(os.path.join(self.root, scene, "SAR", filename))
        rgb =self._load_rgb(os.path.join(self.root, scene, "RGB", filename))
        label = self._load_label(os.path.join(self.root, scene, "gt", filename))
        
        return sar, rgb, label

    # ── Interfaz Dataset ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> dict:
        fname = self.file_list[idx]

        if self.train_list:
            sar, rgb, label = self.aux_load(fname)
        else:
            sar, rgb, label = self.aux_load(fname, self.split)
        
        if self.re_mapping_labels:
            for original, re_map in self.re_mapping_labels.items():
                label[label == original] = re_map

        # Crop aleatorio al patch_size
        sar, rgb, label = self._random_crop(sar, rgb, label)

        # Augmentation (solo en train)
        if self.augment:
            sar, rgb, label = self._apply_augmentation(sar, rgb, label)

        return {
            "sar": sar.float(),  # [2, H, W]  —  SAR Sentinel-1
            "rgb": rgb.float(),  # [3, H, W]  —  Óptico Sentinel-2
            "label": label.long(),  # [H, W]     —  Etiqueta semántica (0–7, 255=ignorar)
            "fname": fname,
        }
