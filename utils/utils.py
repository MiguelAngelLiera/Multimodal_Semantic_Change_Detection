import os
import shutil

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from numpy.typing import ArrayLike

from _datasets.dfc2020_dataset import class_colors

cmap = ListedColormap(class_colors.values())
bounds = np.arange(len(class_colors) + 1)  # [0, 1, 2, 3, 4, 5, 6, 7, 8]
norm = BoundaryNorm(bounds, cmap.N)


def delete_old(folder_path: str, all=False) -> None:
    """Delete old results of a folder.

    Args:
        folder_path (str): path to folder to clean.
    """
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if all:
            if os.path.isfile(file_path):
                os.remove(file_path)
        else:
            shutil.rmtree(file_path)


# Estadísticas de normalización SAR (Sentinel-1 en escala lineal, dB típicos)
SAR_MEAN_DB = np.array([-12.0, -19.0], dtype=np.float32)  # VV, VH
SAR_STD_DB = np.array([5.0, 5.0], dtype=np.float32)

# Estadísticas ImageNet para encoder óptico pre-entrenado en ImageNet
RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def visualizar_sen12ms(
    s1_patch: ArrayLike, s2_patch: ArrayLike, lc_patch: ArrayLike
) -> None:
    """Create graph to visualize patches

    Args:
        s1_patch (ArrayLike): (2, 256, 256)
        s2_patch (ArrayLike): (13, 256, 256)
        lc_patch (ArrayLike): (4, 256, 256)
    """
    s1_patch = s1_patch.numpy()
    s2_patch = s2_patch.numpy()
    if type(lc_patch) != np.ndarray:
        lc_patch = lc_patch.numpy()
    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # 1. Visualizar Sentinel-1 (Radar) - Falso color VV, VH, Ratio

    # desnormalizacion
    s1_patch = (s1_patch * SAR_STD_DB[:, None, None]) + SAR_MEAN_DB[:, None, None]
    vv = s1_patch[0]
    vh = s1_patch[1]
    s1_rgb = np.stack([vv, vh, vv - vh], axis=-1)
    s1_rgb = (s1_rgb + 25) / 25  # Normalización simple para ver algo
    axs[0].imshow(np.clip(s1_rgb, 0, 1))
    axs[0].set_title("S1 Radar (VV, VH, Diff)")

    # 2. Visualizar Sentinel-2 (Óptico RGB)
    # Bandas 4, 3, 2 están en los índices 3, 2, 1
    s2_patch = (s2_patch * RGB_STD[:, None, None]) + RGB_MEAN[:, None, None]
    s2_rgb = s2_patch.transpose(1, 2, 0)
    # El paper usa valores de reflectancia. 3000 es un buen divisor para brillo
    # s2_rgb = np.clip(s2_rgb / 3000, 0, 1)
    axs[1].imshow(s2_rgb)
    axs[1].set_title("S2 Óptico (Color Real)")

    # 3. Visualizar Land Cover (MODIS IGBP)
    # Usamos la primera capa que es el esquema IGBP
    axs[2].imshow(lc_patch, cmap=cmap, norm=norm)
    axs[2].set_title("Etiqueta (Uso de suelo)")

    plt.show()
