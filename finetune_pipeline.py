"""
Phase 2: FINE-TUNING of MSCD-Net on SECOND (Semantic Change Detection).

Available initializations (`init`):
    "dfc2020"  : ImageNet encoders + DFC2020 transfer (E_Y, MFB, MSD)
                 -> proposed approach (DFC2020 pretraining + SECOND fine-tuning)
    "imagenet" : ImageNet encoders, everything else random
                 -> baseline "SECOND fine-tuning only"
    "random"   : everything random (training from scratch)

Two-stage fine-tuning strategy (only when init="dfc2020"):
    stage 1 (epochs 1..freeze_epochs): the transferred modules (E_Y, MFB,
        MSD) are frozen, including their BatchNorm statistics, and only
        E_X, the LSS heads, the SDM and the BC predictor are trained. This
        prevents the new (random) heads from destroying what was learned on
        DFC2020 with large gradients at the beginning.
    stage 2: everything is unfrozen, the encoders and transferred modules use
        lr * backbone_lr_mult and the new modules use lr.

FIXED train/val/test split (7:1:2, fixed seed) stored in `split_file` and
shared by all experiments.

Usage from a notebook:
    from finetune_pipeline import FinetuneConfig, run_finetune
    out = run_finetune(FinetuneConfig(second_root="../second_dataset",
                                      init="dfc2020",
                                      pretrain_ckpt="checkpoints/.../best.pth"))

Usage from the terminal:
    python finetune_pipeline.py second_root ../second_dataset init dfc2020 pretrain_ckpt "checkpoints/.../best.pth"
"""

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime as dt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from torch.optim import SGD
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import Subset

from _datasets.second_dataset import (
    NUM_CLASSES_SECOND,
    SECONDDataset,
    build_second_splits,
)
from losses.losses import FinetuneLoss
from models.mscd_net import MSCDNet, load_dfc2020_pretrain
from utils.engine import (
    FinetuneTask,
    Trainer,
    config_from_cli,
    get_device,
    make_loader,
    mlflow_run,
    set_seed,
)

SCD_METRICS = [
    "loss",
    "SeK",
    "Fscd",
    "mIoU",
    "OA",
    "BC_F1",
    "LSS_mIoU",
    "L_SS",
    "L_BC",
    "L_SC",
    "L_SCD",
]


@dataclass
class FinetuneConfig:
    # Datos
    second_root: str = "../second_dataset"
    split_file: str = "splits/second_split.json"
    split_ratios: list[float] = field(default_factory=lambda: [0.7, 0.1, 0.2])
    split_seed: int = 42
    split_sources: list[str] = field(default_factory=lambda: ["train", "test"])
    crop_size: int | None = 256  # None = imagen completa 512x512
    temporal_swap: bool = False
    # Modelo / inicialización
    init: str = "dfc2020"  # "dfc2020" | "imagenet" | "random"
    pretrain_ckpt: str | None = None
    encoder_x_init: str = "imagenet"  # "imagenet" | "dfc2020_sar_body"
    shared_semantic_branch: bool = True
    num_classes: int = NUM_CLASSES_SECOND
    # Optimización (paper: SGD, lr 0.1, decay 10% cada 2 épocas, batch 2)
    epochs: int = 50
    freeze_epochs: int = 5
    lr: float = 0.1
    backbone_lr_mult: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lr_step: int = 2
    lr_gamma: float = 0.9
    batch_size: int = 4
    eval_batch_size: int = 2
    grad_clip: float = 1.0
    amp: bool = False
    # Pérdida
    w_ss: float = 1.0
    w_bc: float = 1.0
    w_sc: float = 1.0
    gamma_scd: float = 1.0
    bc_pos_weight: float | str | None = None  # float | "auto" | None
    threshold: float = 0.5
    # Evaluación
    monitor: str = "SeK"
    train_eval_subset: int = 0  # >0: evalúa N pares fijos de train en modo eval
    patience: int | None = None
    # Infraestructura
    output_dir: str | None = None
    num_workers: int = 4
    gpu: int = 0
    seed: int = 42
    resume: str | None = None
    mlflow_uri: str | None = "sqlite:///mlflow.db"
    experiment_name: str = "MSCD-Net_finetune_SECOND"
    run_name: str | None = None


def _timestamp():
    return str(dt.now())[:19].replace(":", ".").replace(" ", "_")


def _module_params(model, names):
    return [
        p for n in names if hasattr(model, n) for p in getattr(model, n).parameters()
    ]


def set_frozen(model, names, frozen: bool):
    for p in _module_params(model, names):
        p.requires_grad = not frozen


def build_model(cfg: FinetuneConfig, device) -> tuple:
    model = MSCDNet(
        mode="finetune",
        num_classes_finetune=cfg.num_classes,
        imagenet_init=cfg.init in ("dfc2020", "imagenet"),
        shared_semantic_branch=cfg.shared_semantic_branch,
    )
    transferred = []
    if cfg.init == "dfc2020":
        if not cfg.pretrain_ckpt or not os.path.isfile(cfg.pretrain_ckpt):
            raise FileNotFoundError(
                f"init='dfc2020' requiere pretrain_ckpt válido (recibido: {cfg.pretrain_ckpt})"
            )
        transferred = load_dfc2020_pretrain(
            model, cfg.pretrain_ckpt, cfg.encoder_x_init
        )
    elif cfg.init not in ("imagenet", "random"):
        raise ValueError(f"init desconocido: {cfg.init}")
    return model.to(device), transferred


def run_finetune(cfg: FinetuneConfig | None = None, **overrides) -> dict:
    cfg = cfg or FinetuneConfig()
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.output_dir = (
        cfg.output_dir or f"./checkpoints/finetune_{cfg.init}_{_timestamp()}"
    )
    cfg.run_name = cfg.run_name or os.path.basename(os.path.normpath(cfg.output_dir))
    os.makedirs(cfg.output_dir, exist_ok=True)
    if cfg.crop_size is not None and cfg.crop_size < 128:
        print(
            f"[aviso] crop_size={cfg.crop_size} es muy pequeño: layer4 (1/32) queda casi en "
            "1x1 y las estadísticas de BatchNorm se vuelven inestables. Usar >= 256."
        )

    set_seed(cfg.seed)
    device = get_device(cfg.gpu)
    print(
        f"\n{'=' * 64}\n  FASE 2: FINE-TUNE en SECOND  |  init={cfg.init}  |  device={device}"
    )
    print(f"  output={cfg.output_dir}\n{'=' * 64}")

    #  Datos (partición fija) 
    splits = build_second_splits(
        cfg.second_root,
        cfg.split_file,
        cfg.split_ratios,
        cfg.split_seed,
        cfg.split_sources,
    )
    print("  partición: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    train_ds = SECONDDataset(
        cfg.second_root,
        splits["train"],
        cfg.crop_size,
        augment=True,
        temporal_swap=cfg.temporal_swap,
    )
    val_ds = SECONDDataset(cfg.second_root, splits["val"], None, augment=False)
    test_ds = SECONDDataset(cfg.second_root, splits["test"], None, augment=False)

    train_loader = make_loader(
        train_ds, cfg.batch_size, True, cfg.num_workers, True, cfg.seed
    )
    val_loader = make_loader(val_ds, cfg.eval_batch_size, False, cfg.num_workers)
    test_loader = make_loader(test_ds, cfg.eval_batch_size, False, cfg.num_workers)
    train_eval_loader = None
    if cfg.train_eval_subset:
        te_ds = SECONDDataset(cfg.second_root, splits["train"], None, augment=False)
        idx = np.random.default_rng(cfg.seed).permutation(len(te_ds))[
            : cfg.train_eval_subset
        ]
        train_eval_loader = make_loader(
            Subset(te_ds, sorted(idx.tolist())),
            cfg.eval_batch_size,
            False,
            cfg.num_workers,
        )

    #  Modelo 
    model, transferred = build_model(cfg, device)

    # Grupos de parámetros: "backbone" (encoders + lo transferido) y "head" (nuevo)
    backbone_names = ["encoder_x", "encoder_y"] + [
        m for m in transferred if m not in ("encoder_x", "encoder_y")
    ]
    backbone_ids = {id(p) for p in _module_params(model, backbone_names)}
    backbone = [p for p in model.parameters() if id(p) in backbone_ids]
    head = [p for p in model.parameters() if id(p) not in backbone_ids]
    mult = cfg.backbone_lr_mult if cfg.init != "random" else 1.0
    optimizer = SGD(
        [
            {"params": backbone, "lr": cfg.lr * mult, "name": "backbone"},
            {"params": head, "lr": cfg.lr, "name": "head"},
        ],
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
    )
    scheduler = StepLR(optimizer, step_size=cfg.lr_step, gamma=cfg.lr_gamma)

    #  Sub-fases (congelamiento) 
    frozen_modules = [m for m in transferred if m != "encoder_x"]
    use_freeze = cfg.init == "dfc2020" and cfg.freeze_epochs > 0 and frozen_modules
    state = {"frozen": False}

    def epoch_callback(epoch, trainer):
        if not use_freeze:
            return
        should_freeze = epoch <= cfg.freeze_epochs
        if should_freeze != state["frozen"]:
            set_frozen(model, frozen_modules, should_freeze)
            state["frozen"] = should_freeze
            msg = "congelados" if should_freeze else "descongelados"
            print(
                f"\n  [Sub-fase {'1' if should_freeze else '2'}] módulos {frozen_modules} {msg}"
            )

    def train_mode_hook(m):
        if state["frozen"]:
            for name in frozen_modules:
                getattr(m, name).eval()  # BatchNorm sin actualizar estadísticas

    #  Pérdida 
    pos_w = cfg.bc_pos_weight
    if isinstance(pos_w, str):
        if pos_w.lower() == "auto":
            r = train_ds.change_ratio(max_items=500)
            pos_w = (1 - r) / max(r, 1e-6)
            print(
                f"  proporción de cambio (train)={r:.3f} -> bc_pos_weight={pos_w:.2f}"
            )
        else:
            pos_w = float(pos_w)
    criterion = FinetuneLoss(
        num_classes=cfg.num_classes,
        w_ss=cfg.w_ss,
        w_bc=cfg.w_bc,
        w_sc=cfg.w_sc,
        gamma_scd=cfg.gamma_scd,
        bc_pos_weight=pos_w,
    ).to(device)

    trainer = Trainer(
        model,
        FinetuneTask(cfg.num_classes, cfg.threshold),
        criterion,
        optimizer,
        scheduler,
        device,
        cfg.output_dir,
        monitor=cfg.monitor,
        monitor_mode="min" if "loss" in cfg.monitor.lower() else "max",
        grad_clip=cfg.grad_clip,
        amp=cfg.amp,
        epoch_callback=epoch_callback,
        train_mode_hook=train_mode_hook,
        patience=cfg.patience,
        metric_order=SCD_METRICS,
        config={**asdict(cfg), "transferred_modules": transferred},
    )
    if cfg.resume:
        trainer.resume(cfg.resume)

    params = {**asdict(cfg), "transferred_modules": transferred}
    with mlflow_run(cfg.mlflow_uri, cfg.experiment_name, cfg.run_name, params) as run:
        history = trainer.fit(train_loader, val_loader, cfg.epochs, train_eval_loader)
        test_metrics = trainer.evaluate_best(test_loader, "test")
        summary = {
            "init": cfg.init,
            "run_name": cfg.run_name,
            "transferred_modules": transferred,
            "best_epoch": trainer.best_epoch,
            f"best_val_{cfg.monitor}": trainer.best,
            "test": test_metrics,
            "config": asdict(cfg),
        }
        with open(os.path.join(cfg.output_dir, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
        run.log_artifacts(
            [
                os.path.join(cfg.output_dir, f)
                for f in (
                    "history.csv",
                    "curves.png",
                    "test_metrics.json",
                    "summary.json",
                )
            ]
        )

    print(
        f"\n  Fine-tune completo ({cfg.init}). Mejor val_{cfg.monitor}={trainer.best:.4f} "
        f"(época {trainer.best_epoch}) | test SeK={test_metrics.get('SeK', float('nan')):.4f}\n"
    )
    return {
        "best_path": trainer.best_path,
        "model": model,
        "history": history,
        "test_metrics": test_metrics,
        "output_dir": cfg.output_dir,
    }


if __name__ == "__main__":
    cfg = config_from_cli(FinetuneConfig, "Fine-tune MSCD-Net en SECOND")
    if isinstance(cfg.bc_pos_weight, str) and cfg.bc_pos_weight.lower() != "auto":
        cfg.bc_pos_weight = float(cfg.bc_pos_weight)
    run_finetune(cfg)
