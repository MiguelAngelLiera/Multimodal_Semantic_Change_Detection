"""
SECOND Dataset - fine-tuning of MSCD-Net for Semantic Change Detection.

Yang et al., "Asymmetric Siamese Networks for Semantic Change Detection in
Aerial Images", IEEE TGRS 2022.

Expected structure (as shipped in SECOND_train_set.rar and
SECOND_total_test.zip, once extracted inside `root`):

    root/
        train/  im1/  im2/  label1/  label2/     (2968 pairs)
        test/   im1/  im2/  label1/  label2/     (1694 pairs)

Labels are RGB PNGs with a color map. IMPORTANT: in SECOND, land cover is
ONLY labeled in the areas that changed, white means "no change" (not
"unlabeled"):

    index   RGB color         class
      0     (255,255,255)     No change
      1     (  0,  0,255)     Water
      2     (128,128,128)     Ground (non-vegetated ground surface)
      3     (  0,128,  0)     Low vegetation
      4     (  0,255,  0)     Tree
      5     (128,  0,  0)     Building
      6     (255,  0,  0)     Playground (sports field)

Unrecognized colors -> 255 (ignore).

Fixed split: `build_second_splits` pools all available pairs (train + test)
and splits them 7:1:2 (train/val/test) with a fixed seed, following the
MSCD-Net paper protocol. The split is saved to a JSON file that is reused by
every experiment so that they are comparable.
"""

import json
import os
from collections.abc import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

SECOND_CLASSES = [
    "No change",
    "Water",
    "Ground",
    "Low vegetation",
    "Tree",
    "Building",
    "Playground",
]
SECOND_COLORMAP = [
    (255, 255, 255),
    (0, 0, 255),
    (128, 128, 128),
    (0, 128, 0),
    (0, 255, 0),
    (128, 0, 0),
    (255, 0, 0),
]
NUM_CLASSES_SECOND = 6  # clases semánticas (sin contar "No change")
IGNORE_INDEX = 255

RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_SUBDIRS = ("im1", "im2", "label1", "label2")

# LUT color -> índice (r*65536 + g*256 + b)
_COLOR_KEYS = np.array([r * 65536 + g * 256 + b for r, g, b in SECOND_COLORMAP])


def color_to_index(label: np.ndarray) -> np.ndarray:
    """Converts a SECOND label (RGB [H,W,3] or indices [H,W]) to indices 0..6."""
    if label.ndim == 2:  # ya viene indexada
        out = label.astype(np.int64)
        out[(out < 0) | (out > NUM_CLASSES_SECOND)] = IGNORE_INDEX
        return out
    lab = label[..., :3].astype(np.int64)
    keys = lab[..., 0] * 65536 + lab[..., 1] * 256 + lab[..., 2]
    out = np.full(keys.shape, IGNORE_INDEX, dtype=np.int64)
    for idx, key in enumerate(_COLOR_KEYS):
        out[keys == key] = idx
    return out


def index_to_color(index: np.ndarray) -> np.ndarray:
    """Indices 0..6 -> RGB (to visualize predictions)."""
    cmap = np.array(SECOND_COLORMAP + [(0, 0, 0)] * (256 - len(SECOND_COLORMAP)))
    return cmap[np.clip(index, 0, 255)].astype(np.uint8)


# Partición fija
def list_second_pairs(
    root: str, sources: Sequence[str] = ("train", "test")
) -> list[str]:
    """Lists relative ids ('train/00003.png') that have im1, im2, label1 and label2."""
    ids = []
    for src in sources:
        im1_dir = os.path.join(root, src, "im1")
        if not os.path.isdir(im1_dir):
            print(f"[SECOND] aviso: no existe {im1_dir}, se omite")
            continue
        for f in sorted(os.listdir(im1_dir)):
            if not f.lower().endswith((".png", ".tif", ".tiff", ".jpg")):
                continue
            if all(os.path.isfile(os.path.join(root, src, d, f)) for d in _SUBDIRS):
                ids.append(f"{src}/{f}")
    if not ids:
        raise RuntimeError(
            f"No se encontraron pares en {root}. Estructura esperada: "
            "root/<train|test>/<im1|im2|label1|label2>/*.png"
        )
    return ids


def build_second_splits(
    root: str,
    out_json: str,
    ratios: Sequence[float] = (0.7, 0.1, 0.2),
    seed: int = 42,
    sources: Sequence[str] = ("train", "test"),
    overwrite: bool = False,
) -> dict[str, list[str]]:
    """
    Creates (or loads, if it already exists) the fixed train/val/test split.

    By default it pools the official train + test sets and splits them 7:1:2,
    as in the MSCD-Net paper. If `out_json` already exists and
    overwrite=False, it is simply loaded, so every experiment uses exactly
    the same pairs.
    """
    if os.path.isfile(out_json) and not overwrite:
        print(f"[SECOND] usando partición existente: {out_json}")
        return load_second_splits(out_json)

    assert abs(sum(ratios) - 1.0) < 1e-6, "ratios debe sumar 1"
    ids = list_second_pairs(root, sources)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ids))
    n_tr = round(ratios[0] * len(ids))
    n_va = round(ratios[1] * len(ids))
    splits = {
        "train": sorted(ids[i] for i in perm[:n_tr]),
        "val": sorted(ids[i] for i in perm[n_tr : n_tr + n_va]),
        "test": sorted(ids[i] for i in perm[n_tr + n_va :]),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(
            {"seed": seed, "ratios": list(ratios), "sources": list(sources), **splits},
            fh,
            indent=1,
        )
    print(
        f"[SECOND] partición creada en {out_json}: "
        + ", ".join(f"{k}={len(v)}" for k, v in splits.items())
    )
    return splits


def load_second_splits(path: str) -> dict[str, list[str]]:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    return {k: d[k] for k in ("train", "val", "test")}


# Dataset
class SECONDDataset(Dataset):
    """
    Args:
        root          (str):  SECOND root folder (see the module docstring).
        ids     (list[str]):  relative ids 'train/00003.png' (from the split).
        crop_size (int|None): random crop (training). None = full image
                              (512x512), recommended for val/test.
        augment      (bool):  flips + 90-degree rotations (the same for T1, T2 and
                              labels).
        temporal_swap (bool): randomly swaps T1 <-> T2 (common augmentation
                              in SCD, valid because the semantic branch is
                              shared).

    Returns a dict:
        img1, img2  [3,H,W] float (ImageNet normalization)
        label1/2    [H,W] long  0 = no change, 1..6 = class, 255 = ignore
        change      [H,W] long  1 = change, 0 = no change, 255 = ignore
        fname       str
    """

    def __init__(
        self,
        root: str,
        ids: list[str],
        crop_size: int | None = None,
        augment: bool = False,
        temporal_swap: bool = False,
    ):
        self.root = root
        self.ids = list(ids)
        self.crop_size = crop_size
        self.augment = augment
        self.temporal_swap = temporal_swap
        print(
            f"[SECOND] {len(self.ids)} pares | crop={crop_size} | "
            f"augment={augment} | temporal_swap={temporal_swap}"
        )

    def __len__(self):
        return len(self.ids)

    def _path(self, rel_id: str, sub: str) -> str:
        src, fname = rel_id.split("/", 1)
        return os.path.join(self.root, src, sub, fname)

    @staticmethod
    def _load_img(path: str) -> torch.Tensor:
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        img = (img - RGB_MEAN) / RGB_STD
        return torch.from_numpy(img.transpose(2, 0, 1).copy())

    @staticmethod
    def _load_label(path: str) -> torch.Tensor:
        lab = np.asarray(Image.open(path))
        return torch.from_numpy(color_to_index(lab))

    def _crop(self, tensors):
        p = self.crop_size
        h, w = tensors[0].shape[-2:]
        if p is None or (h <= p and w <= p):
            return tensors
        top = np.random.randint(0, h - p + 1)
        left = np.random.randint(0, w - p + 1)
        return [t[..., top : top + p, left : left + p] for t in tensors]

    @staticmethod
    def _augment(tensors):
        if np.random.random() > 0.5:
            tensors = [torch.flip(t, dims=[-1]) for t in tensors]
        if np.random.random() > 0.5:
            tensors = [torch.flip(t, dims=[-2]) for t in tensors]
        k = np.random.randint(0, 4)
        if k:
            tensors = [torch.rot90(t, k=k, dims=[-2, -1]) for t in tensors]
        return tensors

    def __getitem__(self, idx: int) -> dict:
        rid = self.ids[idx]
        img1 = self._load_img(self._path(rid, "im1"))
        img2 = self._load_img(self._path(rid, "im2"))
        lab1 = self._load_label(self._path(rid, "label1"))
        lab2 = self._load_label(self._path(rid, "label2"))

        img1, img2, lab1, lab2 = self._crop([img1, img2, lab1, lab2])
        if self.augment:
            img1, img2, lab1, lab2 = self._augment([img1, img2, lab1, lab2])
        if self.temporal_swap and np.random.random() > 0.5:
            img1, img2, lab1, lab2 = img2, img1, lab2, lab1

        # cambio binario: en SECOND cualquier clase != 0 implica cambio
        change = (lab1 > 0).long()
        change[(lab1 == IGNORE_INDEX) & (lab2 == IGNORE_INDEX)] = IGNORE_INDEX

        return {
            "img1": img1.contiguous().float(),
            "img2": img2.contiguous().float(),
            "label1": lab1.contiguous().long(),
            "label2": lab2.contiguous().long(),
            "change": change.contiguous(),
            "fname": rid,
        }

    def change_ratio(self, max_items: int | None = None) -> float:
        """Proportion of changed pixels (useful for bc_pos_weight)."""
        n_c = n_t = 0
        for rid in self.ids[:max_items]:
            lab = self._load_label(self._path(rid, "label1"))
            valid = lab != IGNORE_INDEX
            n_c += int(((lab > 0) & valid).sum())
            n_t += int(valid.sum())
        return n_c / max(n_t, 1)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Crea la partición fija de SECOND")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="splits/second_split.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.1, 0.2))
    ap.add_argument("--sources", nargs="+", default=["train", "test"])
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    build_second_splits(a.root, a.out, a.ratios, a.seed, a.sources, a.overwrite)
