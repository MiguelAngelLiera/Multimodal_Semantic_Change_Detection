"""
Phase 1: PRETRAINING of MSCD-Net on DFC2020 (SAR + RGB semantic segmentation).

A single run with a FIXED scene-based split (train / val / test). Every epoch
reports the same metrics (loss, mIoU, Kappa, OA) for train and val, and the
best checkpoint is selected by val_mIoU (previously it was selected by the
training mIoU).

Usage from a notebook:
    from train_pipeline import PretrainConfig, run_pretrain
    out = run_pretrain(PretrainConfig(dfc2020_root="data/complete/", epochs=60))

Usage from the terminal:
    python train_pipeline.py dfc2020_root data/complete/ epochs 60
"""

import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime as dt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Subset

from _datasets.dfc2020_dataset import NUM_CLASSES_DFC2020, DFC2020Dataset
from losses.losses import PretrainLoss
from models.mscd_net import MSCDNet
from utils.engine import (
    PretrainTask,
    Trainer,
    config_from_cli,
    get_device,
    make_loader,
    mlflow_run,
    set_seed,
)

DEFAULT_REMAP = {0: 0, 1: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 6, 9: 7}


@dataclass
class PretrainConfig:
    dfc2020_root: str = "data/complete/"
    output_dir: str | None = None  # None -> ./checkpoints/pretrain_<fecha>
    # Partición fija por escena (sin solapamiento geográfico)
    train_scenes: list[str] = field(
        default_factory=lambda: [
            "MexicoCity",
            "CapeTown",
            "Chabarovsk",
            "KippaRing",
            "Mumbai",
        ]
    )
    val_scenes: list[str] = field(default_factory=lambda: ["BlackForest"])
    test_scenes: list[str] = field(default_factory=lambda: ["BandarAnzali"])
    num_classes: int = NUM_CLASSES_DFC2020
    re_mapping_labels: dict[int, int] = field(
        default_factory=lambda: dict(DEFAULT_REMAP)
    )
    # Optimización (paper: SGD, lr 0.1, decay 10% cada 2 épocas)
    epochs: int = 60
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lr_step: int = 2
    lr_gamma: float = 0.9
    batch_size: int = 10
    eval_batch_size: int = 10
    patch_size: int = 256
    imagenet_init: bool = False
    class_weights: bool = True
    grad_clip: float = 1.0
    amp: bool = False
    # Evaluación
    train_eval_subset: int = 0  # >0: evalúa N muestras fijas de train en modo eval
    patience: int | None = None
    # Infraestructura
    num_workers: int = 4
    gpu: int = 0
    seed: int = 42
    resume: str | None = None
    mlflow_uri: str | None = "sqlite:///mlflow.db"
    experiment_name: str = "MSCD-Net_pretrain_DFC2020"
    run_name: str | None = None


def inverse_class_frequency(distr: dict, num_classes: int) -> torch.Tensor:
    """w_c = N / (C * n_c), 0 for absent classes."""
    N = sum(distr.values())
    w = [
        N / (num_classes * distr[c]) if distr.get(c, 0) else 0.0
        for c in range(num_classes)
    ]
    return torch.tensor(w, dtype=torch.float)


def _timestamp():
    return str(dt.now())[:19].replace(":", ".").replace(" ", "_")


def run_pretrain(cfg: PretrainConfig | None = None, **overrides) -> dict:
    cfg = cfg or PretrainConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.output_dir = cfg.output_dir or f"./checkpoints/pretrain_{_timestamp()}"
    cfg.run_name = cfg.run_name or os.path.basename(os.path.normpath(cfg.output_dir))
    os.makedirs(cfg.output_dir, exist_ok=True)

    overlap = set(cfg.train_scenes) & (set(cfg.val_scenes) | set(cfg.test_scenes))
    assert not overlap, f"Escenas repetidas entre particiones: {overlap}"

    set_seed(cfg.seed)
    device = get_device(cfg.gpu)
    print(f"\n{'=' * 64}\n  FASE 1: PRETRAIN en DFC2020  |  device={device}")
    print(
        f"  train={cfg.train_scenes}\n  val  ={cfg.val_scenes}\n  test ={cfg.test_scenes}"
    )
    print(f"  output={cfg.output_dir}\n{'=' * 64}")

    def ds(scenes, train):
        return DFC2020Dataset(
            cfg.dfc2020_root,
            split="train" if train else "val",
            patch_size=cfg.patch_size,
            augment=train,
            re_mapping_labels=cfg.re_mapping_labels,
            train_list=scenes,
        )

    train_ds, val_ds = ds(cfg.train_scenes, True), ds(cfg.val_scenes, False)
    test_ds = ds(cfg.test_scenes, False) if cfg.test_scenes else None

    train_loader = make_loader(
        train_ds, cfg.batch_size, True, cfg.num_workers, True, cfg.seed
    )
    val_loader = make_loader(val_ds, cfg.eval_batch_size, False, cfg.num_workers)
    test_loader = (
        make_loader(test_ds, cfg.eval_batch_size, False, cfg.num_workers)
        if test_ds
        else None
    )
    train_eval_loader = None
    if cfg.train_eval_subset:
        te_full = ds(cfg.train_scenes, False)
        idx = np.random.default_rng(cfg.seed).permutation(len(te_full))[
            : cfg.train_eval_subset
        ]
        train_eval_loader = make_loader(
            Subset(te_full, sorted(idx.tolist())),
            cfg.eval_batch_size,
            False,
            cfg.num_workers,
        )

    # Pesos por clase calculados SOLO con train y usados también para la
    # pérdida de validación -> las dos pérdidas son comparables.
    weight = None
    if cfg.class_weights:
        distr = train_ds.class_distribution()
        print(f"  Distribución de clases (train): {distr}")
        weight = inverse_class_frequency(distr, cfg.num_classes)

    model = MSCDNet(
        num_classes_pretrain=cfg.num_classes,
        sar_channels=2,
        rgb_channels=3,
        mode="pretrain",
        imagenet_init=cfg.imagenet_init,
    ).to(device)

    optimizer = SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )
    scheduler = StepLR(optimizer, step_size=cfg.lr_step, gamma=cfg.lr_gamma)
    criterion = PretrainLoss(num_classes=cfg.num_classes, weight=weight).to(device)

    trainer = Trainer(
        model,
        PretrainTask(cfg.num_classes),
        criterion,
        optimizer,
        scheduler,
        device,
        cfg.output_dir,
        monitor="mIoU",
        monitor_mode="max",
        grad_clip=cfg.grad_clip,
        amp=cfg.amp,
        patience=cfg.patience,
        metric_order=["loss", "mIoU", "Kappa", "OA"],
        config=asdict(cfg),
    )
    if cfg.resume:
        trainer.resume(cfg.resume)

    with mlflow_run(
        cfg.mlflow_uri, cfg.experiment_name, cfg.run_name, asdict(cfg)
    ) as run:
        history = trainer.fit(train_loader, val_loader, cfg.epochs, train_eval_loader)
        test_metrics = trainer.evaluate_best(test_loader, "test") if test_loader else {}
        run.log_artifacts(
            [
                os.path.join(cfg.output_dir, f)
                for f in ("history.csv", "curves.png", "test_metrics.json")
            ]
        )

    print(
        f"\n  Pretrain completo. Mejor val_mIoU={trainer.best:.4f} (época {trainer.best_epoch})"
    )
    print(f"  Checkpoint para el fine-tune: {trainer.best_path}\n")
    return {
        "best_path": trainer.best_path,
        "model": model,
        "history": history,
        "test_metrics": test_metrics,
        "output_dir": cfg.output_dir,
    }


# Compatibilidad con la API anterior

_LEGACY_KEYS = {
    "pretrain_epochs": "epochs",
    "pretrain_lr": "lr",
    "pretrain_classes": "num_classes",
}


def _from_legacy(kwargs) -> PretrainConfig:
    cfg = PretrainConfig()
    for k, v in kwargs.items():
        k = _LEGACY_KEYS.get(k, k)
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    return cfg


def main(**kwargs):
    """Previous API: main(gpu=0, output_dir=..., dfc2020_root=..., pretrain_epochs=...)."""
    out = run_pretrain(_from_legacy(kwargs))
    return out["best_path"], out["model"], out["history"]


def cross_validation(**kwargs):
    """Deprecated: cross-validation was replaced by a fixed split."""
    print(
        "[aviso] cross_validation() está obsoleto, se ejecuta run_pretrain() con partición fija"
    )
    return run_pretrain(_from_legacy(kwargs))["model"]


if __name__ == "__main__":
    run_pretrain(config_from_cli(PretrainConfig, "Pretrain MSCD-Net en DFC2020"))
