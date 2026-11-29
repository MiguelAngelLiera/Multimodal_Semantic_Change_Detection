"""
DFC2020 Dataset - training for multimodal semantic segmentation:
Data Fusion Contest 2020 (IEEE GRSS).

Modalities:
    - SAR:  Sentinel-1 (2 channels: VV, VH), 10 m resolution
    - RGB:  Sentinel-2 (RGB), 10 m resolution

Semantic classes (labels):
    0:  No Data       <- ignored
    1:  Forest
    2:  Shrubland
    3:  Grassland
    4:  Wetlands
    5:  Croplands
    6:  Urban/Built-up
    7:  Barren
    8: Water
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

DFC2020_LABELS = {
    0: "Forest",  # bosque
    1: "Shrubland",  # arbustos
    # 3: "Savanna",
    2: "Grassland",  # pradera
    3: "Wetlands",  # pantano/humedal
    4: "Croplands",  # cultivo
    5: "Urban/Built-up",  # urbano
    # 8: "Snow/Ice",
    6: "Barren",  # esteril
    7: "Water",  # cuerpo de agua
}

class_colors = {
    "Forest": "#0E5D0E",  # Verde oscuro
    "Shrubland": "#7B3F1B",  # Café / Marrón
    "Grassland": "#A2D149",  # Verde claro / Lima
    "Wetlands": "#4EDCCB",  # Turquesa / Cian
    "Croplands": "#FF6F52",  # Salmón / Naranja suave
    "Urban/Built-up": "#D3D3D3",  # gris
    "Barren": "#F0E68C",  # amarillo
    "Water": "#4169E1",  # Azul real
}

NUM_CLASSES_DFC2020 = (
    8  # clases válidas (1-10) eliminando savanna/ice, re-indexadas a 0-7
)
IGNORE_INDEX = 255  # valor que CrossEntropyLoss ignora

SAR_MEAN_DB = np.array([-12.0, -19.0], dtype=np.float32)  # VV, VH
SAR_STD_DB = np.array([5.0, 5.0], dtype=np.float32)

RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

SCENES = [
    "BandarAnzali",
    "BlackForest",
    "MexicoCity",
    "CapeTown",
    "Chabarovsk",
    "KippaRing",
    "Mumbai",
]


# Dataset
class DFC2020Dataset(Dataset):
    """
    Dataset DFC2020

    Args:
        root       (str):  root of dataset.
        split      (str):  'train' | 'val'.
        patch_size (int):  input path size.
        augment    (bool): data augmentation.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        patch_size: int = 256,
        augment: bool = True,
        train_list: list | None = None,
        re_mapping_labels: list | None = None,
        visualize: bool = False,
    ):
        self.root = root
        self.split = split
        self.patch_size = patch_size
        self.augment = augment and (split == "train")
        self.sar_dir = []
        self.rgb_dir = []
        self.gt_dir = []
        self.train_list = train_list
        self.re_mapping_labels = re_mapping_labels
        self.visualize = visualize

        # LUT para re-mapear etiquetas en una sola operación. Las clases que no
        # aparecen en `re_mapping_labels` (Savanna=2, Snow/Ice=7) pasan a 255
        # (ignorar). Antes se re-mapeaba con un ciclo in-place, lo que dejaba
        # Savanna fusionada con Grassland (2) y Snow/Ice con Water (7).
        self._lut = None
        if re_mapping_labels:
            lut = torch.full((256,), IGNORE_INDEX, dtype=torch.long)
            for original, re_map in re_mapping_labels.items():
                lut[original] = re_map
            self._lut = lut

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

        if len(self.file_list) == 0:
            raise RuntimeError(
                f"No se encontraron archivos .tif en {self.sar_dir}. "
                "r la estructura del directorio."
            )

        print(
            f"[DFC2020] split='{split}' | {len(self.file_list)} muestras | "
            f"patch_size={patch_size} | augment={self.augment}"
        )

    def _check_dirs(self):
        for s_list in [self.sar_dir, self.rgb_dir, self.gt_dir]:
            for d in s_list:
                if not os.path.isdir(d):
                    raise FileNotFoundError(
                        f"Directorio no encontrado: {d}\n"
                        "Verificar la estructura: root/split/SAR|RGB|gt/"
                    )

    def _load_sar(self, path: str, norm=True) -> torch.Tensor:
        """
        Reads SAR image and return a normalized tensor float32 [2, H, W].

        Normalization:
            1. Clip to positive values (avoid log(0))
            2. Conversion to dB:  10 * log10(value)
            3. standarizarion:  (x - mean_dB) / std_dB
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
        if norm:
            sar = np.clip(sar, 1e-6, None)
            sar = 10.0 * np.log10(sar)

        # Estandarización
        sar = (sar - SAR_MEAN_DB[:, None, None]) / SAR_STD_DB[:, None, None]

        return torch.from_numpy(sar)  # [2, H, W]

    def _load_rgb(self, path: str, reflect: float = 10000.0) -> torch.Tensor:
        """
        Reads optical image (Sentinel-2).
        Returns tensor float32 [3, H, W] normalized.
        """
        import rasterio

        with rasterio.open(path) as src:
            rgb = src.read()
            rgb = rgb[[3, 2, 1], :, :]
            rgb = rgb.astype(np.float32)  # [3, H, W]

        # Escalar reflectancia Sentinel-2 a [0, 1]
        # rgb = np.clip(rgb / 10000.0, 0.0, 1.0)
        rgb = np.clip(rgb / reflect, 0.0, 1.0)

        # Normalización ImageNet
        rgb = (rgb - RGB_MEAN[:, None, None]) / RGB_STD[:, None, None]

        return torch.from_numpy(rgb)  # [3, H, W]

    def _load_label(self, path: str) -> torch.Tensor:
        """
        Reads and loads semantic label
        Returns a tensor int64 [H, W] with 0-7 values and 255 (ignore).

        Mapping:
            0         -> 255  (No Data, ignore)
            1 ... 10    -> 0 ... 9  (re-indexed)
        """
        import rasterio

        with rasterio.open(path) as src:
            label = src.read(1).astype(np.int64)  # [H, W]

        # Clase 0 (No Data) -> ignorar
        out = np.full_like(label, IGNORE_INDEX)
        valid = (label >= 1) & (label <= 10)
        out[valid] = label[valid] - 1  # 1...10 -> 0...9

        return torch.from_numpy(out)  # [H, W]

    def _random_crop(self, *tensors):
        """
        Applies the same random crop to all tensors.
        """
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
        Consistent geometric augmentation (same transformation for SAR, RGB and label):
            - horizontal flip(p=0.5)
            - vertical flip (p=0.5)
            - 90 grade rotation k times for k in [0-3]
        """
        if np.random.random() > 0.5:
            tensors = tuple(torch.flip(t, dims=[-1]) for t in tensors)
        if np.random.random() > 0.5:
            tensors = tuple(torch.flip(t, dims=[-2]) for t in tensors)
        k = np.random.randint(0, 4)
        if k > 0:
            tensors = tuple(torch.rot90(t, k=k, dims=[-2, -1]) for t in tensors)
        return tensors

    def aux_load(self, filename, split=None):
        if not split:
            scene = filename.split("_")[2]
        else:
            scene = split

        sar = self._load_sar(
            os.path.join(self.root, scene, "SAR", filename), norm=not self.visualize
        )
        rgb = self._load_rgb(
            os.path.join(self.root, scene, "RGB", filename),
            reflect=3000.0 if self.visualize else 10000.0,
        )
        label = self._load_label(os.path.join(self.root, scene, "gt", filename))

        return sar, rgb, label

    def class_distribution(self) -> dict:
        """
        Counts pixels per class reading ONLY the labels (no SAR/RGB and no
        augmentation). Much faster than iterating over the whole DataLoader.
        """
        counts = torch.zeros(256, dtype=torch.long)
        for fname in self.file_list:
            scene = fname.split("_")[2] if self.train_list else self.split
            path = os.path.join(self.root, scene, "gt", fname)
            label = self._load_label(path)
            if self._lut is not None:
                label = self._lut[label.clamp(0, 255)]
            counts += torch.bincount(label.flatten(), minlength=256)
        return {
            c: int(n) for c, n in enumerate(counts.tolist()) if n and c != IGNORE_INDEX
        }

    # Interfaz Dataset

    def __len__(self) -> int:
        return len(self.file_list)

    def __getitem__(self, idx: int) -> dict:
        fname = self.file_list[idx]

        if self.train_list:
            sar, rgb, label = self.aux_load(fname)
        else:
            sar, rgb, label = self.aux_load(fname, self.split)

        if self._lut is not None:
            label = self._lut[label.clamp(0, 255)]

        # Crop aleatorio al patch_size
        sar, rgb, label = self._random_crop(sar, rgb, label)

        # Augmentation (solo en train)
        if self.augment:
            sar, rgb, label = self._apply_augmentation(sar, rgb, label)

        return {
            "sar": sar.float(),  # [2, H, W]  -  SAR Sentinel-1
            "rgb": rgb.float(),  # [3, H, W]  -  Óptico Sentinel-2
            "label": label.long(),  # [H, W]     -  Etiqueta semántica (0-7, 255=ignorar)
            "fname": fname,
        }
